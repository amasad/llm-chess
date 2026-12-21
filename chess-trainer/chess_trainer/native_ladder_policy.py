"""Rate DeepMind's searchless-chess action-value models on the house Elo ladder.

The native models need JAX, which lives in its own virtual environment
(``artifacts/native-venv``) so it never collides with the training stack. The
ladder therefore talks to the model through worker processes: each worker
loads the hash-verified checkpoint once, reads one JSON line per position
(the full move list from the start position, so the upstream repetition rule
sees real history) and answers with the move it plays.

The policy played is upstream's own: expected value over the 128 return
buckets for every legal action, the fivefold/claimable-threefold clamp to 0.5,
and argmax with upstream's action-id tie-break. No project finishing guards,
no opening variance and no Stockfish involvement on the candidate's side.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import chess

HERE = Path(__file__).resolve().parent.parent
VENV_PYTHON = HERE / "artifacts" / "native-venv" / "bin" / "python"
ASSETS = HERE / "artifacts" / "native-assets"
SAMPLER_PREFIX = "native:"


def policy_label(model: str) -> str:
    if model.startswith("av:"):
        return (f"our action-value transformer {Path(model[3:]).name} trained by "
                "chess_trainer.av_train (expected-value argmax; draw-repetition rule; "
                "no guards, no opening variance)")
    return (f"native searchless-chess {model} action-value argmax "
            "(upstream repetition rule; no guards, no opening variance)")


class _Worker:
    def __init__(self, model: str, core: int):
        # One core per worker, pinned: an unpinned JAX process spins up a
        # thread per core and starves the time-limited Stockfish opponent,
        # which would quietly weaken every UCI_Elo rung.
        env = dict(os.environ, PYTHONPATH=str(HERE), JAX_PLATFORMS="cpu",
                   XLA_FLAGS="--xla_cpu_multi_thread_eigen=false",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.proc = subprocess.Popen(
            ["taskset", "-c", str(core), str(VENV_PYTHON), "-u", "-m",
             "chess_trainer.native_ladder_policy", "serve", model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, env=env, cwd=str(HERE),
        )
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"native worker failed to start: {ready!r}")

    def move(self, board: chess.Board) -> chess.Move:
        line = json.dumps({"moves": [m.uci() for m in board.move_stack]})
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        answer = json.loads(self.proc.stdout.readline())
        if "error" in answer:
            raise RuntimeError(f"native worker error: {answer['error']}")
        move = chess.Move.from_uci(answer["move"])
        if move not in board.legal_moves:
            raise RuntimeError(f"native worker returned illegal {move} for {board.fen()}")
        return move

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


class NativeBatchPolicy:
    """Elo-ladder batch policy backed by a pool of native workers."""

    def __init__(self, model: str, workers: int | None = None):
        n = workers or int(os.environ.get("NATIVE_WORKERS", "2"))
        first = int(os.environ.get("NATIVE_FIRST_CORE", str((os.cpu_count() or 8) - n)))
        self.pool: "queue.Queue[_Worker]" = queue.Queue()
        self._all = []
        lock = threading.Lock()

        def start(i):
            w = _Worker(model, first + i)
            with lock:
                self._all.append(w)
            self.pool.put(w)

        with concurrent.futures.ThreadPoolExecutor(n) as ex:
            list(ex.map(start, range(n)))
        self.n = n

    def _one(self, board: chess.Board) -> chess.Move:
        w = self.pool.get()
        try:
            return w.move(board)
        finally:
            self.pool.put(w)

    def __call__(self, boards):
        from chess_trainer.evaluate import PolicyMove

        with concurrent.futures.ThreadPoolExecutor(self.n) as ex:
            moves = list(ex.map(self._one, boards))
        return [PolicyMove(move=m, from_model=True, forfeit=False, format_ok=True)
                for m in moves]

    def close(self) -> None:
        for w in self._all:
            w.close()


def _serve(model: str) -> None:
    if model.startswith("av:"):
        # Our own trained model (chess_trainer.av_model), not DeepMind's.
        from chess_trainer.av_model import Player

        policy = Player(model[3:])
        print("READY", flush=True)
        for line in sys.stdin:
            try:
                board = chess.Board()
                for uci in json.loads(line)["moves"]:
                    board.push_uci(uci)
                print(json.dumps({"move": policy(board).uci()}), flush=True)
            except Exception as exc:
                print(json.dumps({"error": repr(exc)}), flush=True)
        return
    from chess_trainer.chess_native_reference import load_native

    policy, _ = load_native(ASSETS / "searchless_chess", ASSETS / model / "6400000", model=model)
    print("READY", flush=True)
    for line in sys.stdin:
        try:
            board = chess.Board()
            for uci in json.loads(line)["moves"]:
                board.push_uci(uci)
            print(json.dumps({"move": policy(board).uci()}), flush=True)
        except Exception as exc:  # report, never substitute a move
            print(json.dumps({"error": repr(exc)}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "serve":
        _serve(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "smoke":
        p = NativeBatchPolicy(sys.argv[2], workers=1)
        print([m.move.uci() for m in p([chess.Board()])])
        p.close()
    else:
        raise SystemExit("usage: python -m chess_trainer.native_ladder_policy serve <9M|136M|270M>")
