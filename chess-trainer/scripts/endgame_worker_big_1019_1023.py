import multiprocessing as mp, os
from chess_trainer import tablebase_pipeline as tp

SEEDS = (1019, 1023,)
ROWS = 800000

def go(seed):
    sp = os.environ.get("SYZYGY_PATH", tp.DEFAULT_SYZYGY_PATH)
    n = sum(1 for _ in tp.generate_examples(
        num_positions=ROWS, syzygy_path=sp, seed=seed, seen_fens=set()))
    print("done seed", seed, n, flush=True)

if __name__ == "__main__":
    sp = os.environ.get("SYZYGY_PATH", tp.DEFAULT_SYZYGY_PATH)
    tp.ensure_tablebases(sp)
    ps = [mp.Process(target=go, args=(s,)) for s in SEEDS]
    [p.start() for p in ps]
    [p.join() for p in ps]
    print("worker done", flush=True)
