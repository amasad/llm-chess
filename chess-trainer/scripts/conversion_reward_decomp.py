"""Reward decomposition for the conversion lane (task #411) -- the pre-training gate.

The R1-Zero campaign taught this project an expensive lesson: a reward term that
*looks* well-shaped can register ~0% of the variance GRPO actually learns from,
and you only find out after burning a chunk. So before the conversion chunk is
armed, this harness runs one training-shaped rollout batch on the SFT base and
measures whether the conversion terms carry real signal on the won-position
corpus.

What it does, exactly once per invocation:

1. draw a stratified batch from ``conversion_corpus`` (winning / crushing / mate);
2. sample a GRPO group per position from the base sampler at the training
   temperature -- the same call ``rl_train`` makes;
3. score every candidate **twice** through the production reward
   (``rl_env.compute_reward``) off one shared, deterministic Stockfish eval
   cache: once with ``rl_conversion_reward`` off, once on;
4. split each candidate's reward into components and check they add up exactly:

       legality  (-1.0/-1.1 illegal floor, else 0)
     + cp_loss   (the unshaped legal/terminal reward: what ships today)
     + conv_mate (mate-progress credit)
     - conv_drop (threshold-crossing penalty)
     = total     (the reward with conversion on)

5. attribute variance: ``Cov(c, total) / Var(total)``, both globally and
   **within GRPO groups** (each component centered on its group mean). The
   within-group number is the decision-relevant one -- GRPO's advantages are
   group-centered, so a term that only moves the *between*-position mean
   contributes nothing to the gradient.

The pre-registered pass thresholds live in the design doc
(``docs/research/CONVERSION_RL_DESIGN.md``) and are enforced here so the verdict
cannot be moved after seeing the numbers.

Usage::

    PYTHONPATH=chess-trainer python chess-trainer/scripts/conversion_reward_decomp.py

Env: ``CONV_DECOMP_SAMPLER`` (default: the registry default's sampler),
``CONV_DECOMP_POSITIONS`` (default: ``RL_BATCH_SIZE``), ``RL_GROUP_SIZE``.
Writes ``artifacts/runs/conversion_reward_decomp.json``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import statistics

import chess

from chess_trainer import checkpoints, conversion_corpus, rl_env
from chess_trainer import stockfish_engine as sf
from chess_trainer.config import Config
from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.tinker_io import (
    make_service_client,
    make_sampling_params,
    batch_sample_moves,
)

ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
OUT = os.path.join(ART, "runs", "conversion_reward_decomp.json")

COMPONENTS = ("legality", "cp_loss", "conv_mate", "conv_drop")

# --- Pre-registered gate (see docs/research/CONVERSION_RL_DESIGN.md) -------- #
# The conversion terms must carry at least this share of the *within-group*
# reward variance, and the drop penalty must actually fire, before a chunk is
# armed. Set before running; do not move after seeing the numbers.
GATE_VAR_SHARE = 0.05
GATE_DROP_FIRE_RATE = 0.05


def _cov(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / len(xs)


def _shares(rows: list[dict], key: str = "") -> dict:
    """``Cov(component, total) / Var(total)`` for each component (sums to 1)."""
    totals = [r[f"{key}total"] for r in rows]
    var = _cov(totals, totals)
    if var <= 0:
        return {c: 0.0 for c in COMPONENTS} | {"var_total": 0.0}
    out = {c: _cov([r[f"{key}{c}"] for r in rows], totals) / var for c in COMPONENTS}
    out["var_total"] = var
    return out


def score_components(pool, batch, cfg_on: Config, cfg_off: Config) -> list[list[dict]]:
    """Per-candidate reward components off one shared Stockfish eval cache.

    Mirrors ``rl_env.score_batch``'s record/lookup two-pass exactly (recording
    under ``cfg_on``, whose evaluated-board set is a superset of ``cfg_off``'s),
    so the totals here are the same numbers a training step would see.
    """
    needed: dict[str, chess.Board] = {}

    def _record(b: chess.Board) -> int:
        needed.setdefault(b.fen(), b)
        return 0

    for board, texts in batch:
        for text in texts:
            rl_env.compute_reward(None, board, text, cfg_on, baseline_cp=None,
                                  evaluate=_record)
    fens = list(needed)
    cps = pool.evaluate_many([needed[f] for f in fens], cfg_on.rl_reward_depth)
    cache = dict(zip(fens, cps))

    def _lookup(b: chess.Board) -> int:
        return cache[b.fen()]

    win = max(1, cfg_on.rl_conversion_winning_cp)
    out: list[list[dict]] = []
    for board, texts in batch:
        group = []
        for text in texts:
            off = rl_env.compute_reward(None, board, text, cfg_off, evaluate=_lookup)
            on = rl_env.compute_reward(None, board, text, cfg_on, evaluate=_lookup)
            drop = mate = 0.0
            terminal = None
            if off.legal:
                parsed = rl_env._parse_rl_move(text, board, cfg_on)
                after = board.copy()
                after.push(parsed.move)
                if after.is_checkmate():
                    # Nothing is evaluated on this branch, so there is no
                    # baseline in the cache to look up -- and nothing to shape.
                    terminal = "checkmate"
                elif after.is_game_over():
                    terminal = "draw"
                    if cache[board.fen()] >= win:
                        drop = max(0.0, min(1.0, cfg_on.rl_conversion_drop_penalty))
                else:
                    d, mate = rl_env.conversion_shaping(
                        cache[board.fen()], -cache[after.fen()], cfg_on)
                    drop = min(1.0, d)
            comp = {
                "legality": off.reward if not off.legal else 0.0,
                "cp_loss": off.reward if off.legal else 0.0,
                "conv_mate": mate,
                "conv_drop": -drop,
                "total": on.reward,
                "legal": off.legal,
                "terminal": terminal,
            }
            # Exactness: the split must reproduce the production reward.
            recomposed = sum(comp[c] for c in COMPONENTS)
            assert abs(recomposed - comp["total"]) < 1e-9, (recomposed, comp)
            group.append(comp)
        out.append(group)
    return out


def main() -> int:
    cfg = Config()
    cfg_on = dataclasses.replace(cfg, rl_conversion_reward=True)
    cfg_off = dataclasses.replace(cfg, rl_conversion_reward=False)

    sampler = os.environ.get("CONV_DECOMP_SAMPLER", "").strip()
    parent_id = checkpoints.get_default_id()
    if not sampler:
        entry = checkpoints.get_default_checkpoint()
        if not entry:
            raise SystemExit("no registry default -- set CONV_DECOMP_SAMPLER")
        sampler = entry["sampler_path"]
    n_pos = int(os.environ.get("CONV_DECOMP_POSITIONS", str(cfg.rl_batch_size)))

    positions = conversion_corpus.load_positions(cfg_on, n=n_pos, seed=0)
    print("== conversion reward decomposition ==")
    print(f"  base sampler : {sampler}")
    print(f"  positions    : {len(positions)}  group size: {cfg.rl_group_size}")

    client = make_service_client().create_sampling_client(model_path=sampler)
    tokenizer = client.get_tokenizer()
    temp = cfg.rl_explore_temperature or cfg.rl_temperature
    params = make_sampling_params(cfg, temperature=temp)
    print(f"  sampling at temperature {temp} ...", flush=True)
    group_samples = batch_sample_moves(
        client, tokenizer, [p.prompt for p in positions], cfg.rl_group_size, params)

    batch = [(pos.board, [s.text for s in samples])
             for pos, samples in zip(positions, group_samples)]
    print("  scoring (conversion off + on, one shared eval cache) ...", flush=True)
    with sf.EnginePool(size=cfg.rl_score_workers) as pool:
        groups = score_components(pool, batch, cfg_on, cfg_off)

    # Flatten, with per-group centering (what GRPO's advantages actually see).
    flat: list[dict] = []
    rank_changed = 0
    groups_with_conv_spread = 0
    for group in groups:
        means = {c: statistics.fmean([g[c] for g in group])
                 for c in (*COMPONENTS, "total")}
        conv = [g["conv_mate"] + g["conv_drop"] for g in group]
        if max(conv) - min(conv) > 1e-9:
            groups_with_conv_spread += 1
        off_best = max(range(len(group)), key=lambda i: group[i]["legality"] + group[i]["cp_loss"])
        on_best = max(range(len(group)), key=lambda i: group[i]["total"])
        if off_best != on_best:
            rank_changed += 1
        for g in group:
            row = dict(g)
            for c in (*COMPONENTS, "total"):
                row[f"g_{c}"] = g[c] - means[c]
            flat.append(row)

    legal = [r for r in flat if r["legal"]]
    n = len(flat)
    report = {
        "sampler": sampler,
        "checkpoint_id": parent_id,
        "positions": len(positions),
        "group_size": cfg.rl_group_size,
        "candidates": n,
        "legal_rate": round(len(legal) / max(1, n), 4),
        "winning_cp": cfg_on.rl_conversion_winning_cp,
        "drop_penalty": cfg_on.rl_conversion_drop_penalty,
        "mate_bonus": cfg_on.rl_conversion_mate_bonus,
        "mate_stall": cfg_on.rl_conversion_mate_stall,
        "reward_depth": cfg.rl_reward_depth,
        "means": {c: round(statistics.fmean([r[c] for r in flat]), 4)
                  for c in (*COMPONENTS, "total")},
        "stdev": {c: round(statistics.pstdev([r[c] for r in flat]), 4)
                  for c in (*COMPONENTS, "total")},
        "var_share_global": {k: round(v, 4) for k, v in _shares(flat).items()},
        "var_share_within_group": {k: round(v, 4) for k, v in _shares(flat, "g_").items()},
        "drop_fire_rate_legal": round(
            sum(1 for r in legal if r["conv_drop"] < 0) / max(1, len(legal)), 4),
        "mate_fire_rate_legal": round(
            sum(1 for r in legal if r["conv_mate"] > 0) / max(1, len(legal)), 4),
        "groups_with_conversion_spread": round(
            groups_with_conv_spread / max(1, len(groups)), 4),
        "argmax_changed_rate": round(rank_changed / max(1, len(groups)), 4),
        "gate": {"var_share_min": GATE_VAR_SHARE, "drop_fire_rate_min": GATE_DROP_FIRE_RATE},
    }
    w = report["var_share_within_group"]
    conv_share = w["conv_mate"] + w["conv_drop"]
    report["conversion_var_share_within_group"] = round(conv_share, 4)
    report["pass"] = bool(
        conv_share >= GATE_VAR_SHARE
        and report["drop_fire_rate_legal"] >= GATE_DROP_FIRE_RATE)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    write_json_atomic(OUT, report)

    print(f"\n  candidates {n}  legal {report['legal_rate']:.3f}")
    print("  component            mean     sd    var-share(global)  var-share(in-group)")
    for c in (*COMPONENTS, "total"):
        gs = report["var_share_global"].get(c)
        ws = report["var_share_within_group"].get(c)
        print(f"  {c:<18} {report['means'][c]:>7.3f} {report['stdev'][c]:>6.3f}"
              f"{'' if gs is None else f'{gs:>16.3f}'}"
              f"{'' if ws is None else f'{ws:>18.3f}'}")
    print(f"\n  drop fires on {report['drop_fire_rate_legal']:.1%} of legal candidates, "
          f"mate credit on {report['mate_fire_rate_legal']:.1%}")
    print(f"  groups with conversion spread: {report['groups_with_conversion_spread']:.1%}"
          f"   argmax flipped by conversion: {report['argmax_changed_rate']:.1%}")
    print(f"  conversion within-group variance share: {conv_share:.1%} "
          f"(gate >= {GATE_VAR_SHARE:.0%}, drop fire >= {GATE_DROP_FIRE_RATE:.0%})")
    print(f"\n  GATE: {'PASS -- the term registers; the chunk may be armed' if report['pass'] else 'FAIL -- do not train'}")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
