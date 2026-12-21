"""Train our action-value transformer (``av_model``) on published labels.

Chapter note
------------
Each training example is *(position, move, win probability after the move)*.
The labels come from DeepMind's ChessBench release: Stockfish 16 evaluated
every legal move of about 15M positions for 50 ms each. Each shard is a
"bag" file of length-prefixed records. The model, objective, optimiser,
schedule and data pipeline are ours.

The pipeline:

1. **Sampling.** Worker processes draw uniformly random record indices across
   all downloaded shards. A shard stores every move of a position next to
   each other, so random access is what decorrelates a batch.
2. **Tokenising.** ``av_model.encode`` turns (FEN, move) into 78 small
   integers. The win probability stays a float, and the loss turns it into a
   smeared histogram (HL-Gauss).
3. **Optimising.** AdamW with linear warmup and cosine decay, gradient
   clipping at 1.0, and an exponential moving average (EMA) of the weights.
   We save the EMA weights because they play more steadily than the raw ones.
4. **Bounding.** The run stops at ``--max-steps`` *or* at ``--deadline``
   (a UTC epoch), whichever comes first. On a rented GPU the deadline makes
   cost a hard number, not an estimate.

Every ``--eval-every`` steps it reports held-out loss and **best-move
agreement** on the test split: for each test position, does the move with
the highest predicted value match the move with the highest label? That is
the cheapest proxy for playing strength. The ladder is still the judge.
"""
from __future__ import annotations

import argparse
import glob
import json
import mmap
import multiprocessing as mp
import os
import struct
import time
from pathlib import Path

import numpy as np

from chess_trainer import av_model


# ---------------------------------------------------------------------------
# Bag reading (our own minimal reader for the published record format)


class Bag:
    """Random access into one bag file: records, then a uint64 limits table."""

    def __init__(self, path: str):
        fd = os.open(path, os.O_RDONLY)
        try:
            self.buf = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        (index_start,) = struct.unpack("<Q", self.buf[-8:])
        self.limits = np.frombuffer(self.buf, dtype="<i8", offset=index_start,
                                    count=(len(self.buf) - index_start) // 8)

    def __len__(self) -> int:
        return len(self.limits)

    def record(self, i: int) -> tuple[str, str, float]:
        start = int(self.limits[i - 1]) if i else 0
        b = self.buf[start:int(self.limits[i])]
        out, j = [], 0
        for _ in range(2):
            n = shift = 0
            while True:
                c = b[j]
                j += 1
                n |= (c & 0x7F) << shift
                shift += 7
                if not c & 0x80:
                    break
            out.append(b[j:j + n].decode())
            j += n
        return out[0], out[1], struct.unpack(">d", b[j:j + 8])[0]


def _batches(paths, batch, seed, q):
    bags = [Bag(p) for p in paths]
    sizes = np.array([len(b) for b in bags], dtype=np.float64)
    rng = np.random.default_rng(seed)
    while True:
        which = rng.choice(len(bags), size=batch, p=sizes / sizes.sum())
        fens, moves, probs = [], [], []
        for k in which:
            f, m, p = bags[k].record(int(rng.integers(len(bags[k]))))
            fens.append(f)
            moves.append(m)
            probs.append(p)
        q.put((av_model.encode(fens, moves), np.asarray(probs, dtype=np.float32)))


def held_out(path: str, positions: int, seed: int = 0):
    """All labelled moves of ``positions`` random test positions.

    The test bag is not ordered by position, so we scan it once and group
    records by FEN. Only positions with at least two labelled moves can test
    move choice.
    """
    bag = Bag(path)
    by_fen: dict[str, list] = {}
    for i in range(len(bag)):
        rec = bag.record(i)
        by_fen.setdefault(rec[0], []).append(rec)
    fens = sorted(f for f, rows in by_fen.items() if len(rows) >= 2)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(fens), size=min(positions, len(fens)), replace=False)
    groups = [by_fen[fens[k]] for k in sorted(pick)]
    tokens = av_model.encode([r[0] for g in groups for r in g], [r[1] for g in groups for r in g])
    probs = np.array([r[2] for g in groups for r in g], dtype=np.float32)
    sizes = np.array([len(g) for g in groups])
    return tokens, probs, sizes


# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="glob of training bag shards")
    ap.add_argument("--test", required=True, help="test-split bag (held out)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=400_000)
    ap.add_argument("--deadline", type=float, default=0, help="UTC epoch to stop by")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-positions", type=int, default=2000)
    ap.add_argument("--save-minutes", type=float, default=15)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--bf16", type=int, default=1)
    args = ap.parse_args(argv)

    import jax
    import jax.numpy as jnp
    import optax

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("a")

    def emit(row):
        row["ts"] = time.time()
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    paths = sorted(glob.glob(args.data))
    if not paths:
        raise SystemExit(f"no shards match {args.data}")
    cfg = av_model.ModelConfig(layers=args.layers, width=args.width, heads=args.heads)
    model = av_model.build(cfg)
    params = model.init(jax.random.PRNGKey(args.seed),
                        np.zeros((2, av_model.SEQ_LEN), dtype=np.uint16))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    # Learning-rate schedule: linear warmup, then cosine decay to 5% of peak.
    # Progress is the larger of step/max_steps and elapsed/(deadline window),
    # so a run bounded by wall clock still finishes its cool-down on time.
    t_start = time.time()

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * step / args.warmup
        frac = step / args.max_steps
        if args.deadline:
            frac = max(frac, (time.time() - t_start) / max(1.0, args.deadline - t_start))
        frac = min(1.0, frac)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))

    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.inject_hyperparams(optax.adamw)(
                          learning_rate=args.lr, b1=0.9, b2=0.98, weight_decay=0.01))
    opt_state = opt.init(params)
    ema = params
    step = 0

    ckpt = out / "latest.npz"
    state_file = out / "state.json"
    if ckpt.exists() and state_file.exists():
        # Resume: the EMA weights are the checkpoint, and the optimiser restarts.
        # A short warmup is cheaper than shipping the optimiser state around.
        loaded, _, meta = av_model.load_params(ckpt)
        params = ema = jax.tree_util.tree_map(jnp.asarray, loaded)
        step = int(json.loads(state_file.read_text())["step"])
        opt_state = opt.init(params)
        emit({"event": "resumed", "step": step})

    emit({"event": "start", "params": int(n_params), "model": cfg.as_dict(),
          "shards": len(paths), "batch": args.batch, "lr": args.lr,
          "max_steps": args.max_steps, "devices": [str(d) for d in jax.devices()]})

    # Mixed precision: master weights and optimiser stay float32; the forward
    # and backward passes run in bfloat16 (tensor cores), logits back in f32.
    compute = jnp.bfloat16 if args.bf16 else jnp.float32

    def loss_fn(p, tokens, probs):
        pc = jax.tree_util.tree_map(lambda x: x.astype(compute), p)
        logits = model.apply(pc, tokens).astype(jnp.float32)
        target = av_model.hl_gauss_targets(probs)
        return optax.softmax_cross_entropy(logits, target).mean()

    @jax.jit
    def train_step(p, e, s, tokens, probs, lr):
        s[1].hyperparams["learning_rate"] = lr
        loss, grads = jax.value_and_grad(loss_fn)(p, tokens, probs)
        updates, s = opt.update(grads, s, p)
        p = optax.apply_updates(p, updates)
        e = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b, e, p)
        return p, e, s, loss

    @jax.jit
    def predict_values(p, tokens):
        logits = model.apply(p, tokens)
        return jax.nn.softmax(logits, -1) @ jnp.asarray(av_model.BUCKET_CENTRES), logits

    test_tokens, test_probs, test_sizes = held_out(args.test, args.eval_positions)
    emit({"event": "held_out", "positions": int(len(test_sizes)), "rows": int(len(test_probs))})

    def evaluate(p):
        vals, losses = [], []
        for i in range(0, len(test_tokens), 4096):
            t = test_tokens[i:i + 4096]
            pad = np.zeros((4096, av_model.SEQ_LEN), dtype=np.uint16)
            pad[: len(t)] = t
            v, logits = predict_values(p, pad)
            vals.append(np.asarray(v)[: len(t)])
            tgt = av_model.hl_gauss_targets(jnp.asarray(np.pad(test_probs[i:i + 4096],
                                                               (0, 4096 - len(t)))))
            ce = np.asarray(optax.softmax_cross_entropy(logits, tgt))[: len(t)]
            losses.append(ce)
        vals = np.concatenate(vals)
        agree, regret, o = 0, 0.0, 0
        for n in test_sizes:
            pv, lv = vals[o:o + n], test_probs[o:o + n]
            agree += int(np.argmax(pv) == np.argmax(lv))
            regret += float(lv.max() - lv[np.argmax(pv)])
            o += n
        return {"test_loss": float(np.concatenate(losses).mean()),
                "best_move_agreement": agree / len(test_sizes),
                "mean_win_prob_regret": regret / len(test_sizes)}

    def save(tag="latest"):
        tmp = out / f"{tag}.tmp.npz"
        av_model.save_params(tmp, jax.device_get(ema), cfg,
                             {"step": step, "trained_by": "chess_trainer.av_train",
                              "labels": "ChessBench action-value (published)"})
        tmp.replace(out / f"{tag}.npz")
        state_file.write_text(json.dumps({"step": step, "saved_at": time.time()}))

    ctx = mp.get_context("spawn")  # JAX is multithreaded: never fork it
    q = ctx.Queue(maxsize=64)
    procs = [ctx.Process(target=_batches, args=(paths, args.batch, args.seed + step + k, q),
                        daemon=True) for k in range(args.workers)]
    for pr in procs:
        pr.start()

    last_save, t0, seen, wait = time.time(), time.time(), 0, 0.0
    stop_reason = "max_steps"
    while step < args.max_steps:
        if args.deadline and time.time() > args.deadline:
            stop_reason = "deadline"
            break
        tw = time.perf_counter()
        tokens, probs = q.get()
        wait += time.perf_counter() - tw
        lr = lr_at(step)
        params, ema, opt_state, loss = train_step(params, ema, opt_state, tokens, probs,
                                                  np.float32(lr))
        step += 1
        seen += len(probs)
        if step % 200 == 0:
            dt = time.time() - t0
            emit({"step": step, "loss": float(loss), "lr": round(lr, 7),
                  "samples_per_s": round(seen / dt), "data_wait": round(wait / dt, 3),
                  "queue": q.qsize()})
            t0, seen, wait = time.time(), 0, 0.0
        if step % args.eval_every == 0:
            emit({"step": step, "event": "eval", **evaluate(ema)})
        if time.time() - last_save > args.save_minutes * 60:
            save()
            last_save = time.time()

    save()
    final = evaluate(ema)
    emit({"step": step, "event": "done", "stop_reason": stop_reason, **final})
    for pr in procs:
        pr.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
