"""Reward-component decomposition for the r1zero chunk checkpoints.

For each chunk's best (end-of-chunk) sampler checkpoint, re-run one training-
style rollout batch under the attempt-3 campaign config and record every reward
component *separately* per candidate:

  * legality / illegal floor  (-1.0 on the illegal branch, else 0)
  * cp-loss term              ((1-w) * 2*winprob(-cp_loss); full weight when the
                               candidate immediately ends the game and is not blended)
  * CoT shaping               ((1-w) * (reason_bonus - format/length penalty))
  * completion (terminal)     (w * outcome term when the greedy continuation
                               reached a real end: win/draw/loss)
  * survival / forfeit ramp   (w * outcome term when the continuation survived
                               the window or forfeited (capped ramp))
  * entropy bonus             (rl_entropy_coef * per-token surprisal, exactly as
                               shaped into the GRPO advantage in attempt 3)
  * total                     (sum of the above == shaped reward pre-centering)

One scoring pass per checkpoint (same cost shape as a single training step's
rollout+score). Components are recovered exactly: the outcome term is
reconstructed from score_batch_outcome's diagnostics (result/plies/budget), the
CoT penalty/bonus are pure functions of the text, and the cp term falls out of
the blend algebra -- no second engine pass.

Variance attribution: fraction_i = Cov(c_i, total) / Var(total)  (sums to 1
across components, covariances included where they fall).

Usage:
  PYTHONPATH=chess-trainer python chess-trainer/scripts/r1zero_reward_decomp.py [chunk ...]
Writes artifacts/runs/r1zero_reward_decomp.json (all chunks, incrementally).
"""
from __future__ import annotations

import json
import os
import statistics
import sys

# Campaign env recipe FIRST (it is applied at import time), so CONFIG reads the
# exact attempt-3 knobs. Window is pinned to 24 for cross-checkpoint
# comparability (chunk 4 trained at the adapted 12 -- noted in the report).
from chess_trainer import r1zero_campaign as camp  # noqa: F401  (env side-effect)
from chess_trainer.config import CONFIG
from chess_trainer import rl_env, river_io
from chess_trainer import stockfish_engine as sf
from chess_trainer.r1zero_campaign import TokenMeter, _make_batch_sampler, _make_move_sampler, _per_token_surprisal

ART = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
STATE = os.path.join(ART, "runs", "r1zero_campaign.state.json")
OUT = os.path.join(ART, "runs", "r1zero_reward_decomp.json")

COMPONENTS = ("legality", "cp_loss", "cot_shaping", "completion", "survival_forfeit", "entropy", "total")


def _outcome_term_from_diag(d: dict, budget: int, cfg) -> float:
    if d["terminal"]:
        return {"win": cfg.rl_outcome_win_value,
                "draw": cfg.rl_outcome_draw_value,
                "loss": cfg.rl_outcome_loss_value}[d["result"]]
    if d["forfeited"]:
        cap = min(cfg.rl_outcome_survive_value, cfg.rl_outcome_loss_value)
        return cap * (d["plies"] / max(1, budget))
    return cfg.rl_outcome_survive_value


def decompose_checkpoint(ckpt_uri: str, cfg, engine, pool, meter: TokenMeter) -> dict:
    sc = river_io.RiverSamplingClient(checkpoint=ckpt_uri)
    tokenizer = river_io.get_tokenizer()
    harvest = _make_move_sampler(sc, tokenizer, cfg, meter, cfg.rl_temperature)
    greedy = _make_move_sampler(sc, tokenizer, cfg, meter, 0.0)
    explore_t = cfg.rl_explore_temperature or cfg.rl_temperature
    group_sampler = _make_batch_sampler(
        sc, tokenizer, river_io.make_sampling_params(cfg, temperature=explore_t), meter)

    print(f"  harvesting on-policy positions (batch={cfg.rl_batch_size}) ...", flush=True)
    batch = rl_env.generate_onpolicy_positions(
        sc, tokenizer, engine, cfg, cfg.rl_batch_size, seed=0, move_sampler=harvest)
    if not batch:
        raise RuntimeError("on-policy harvest returned no positions")

    print(f"  sampling groups (G={cfg.rl_group_size}) ...", flush=True)
    group_samples = group_sampler([pos.prompt for pos in batch], cfg.rl_group_size)

    print(f"  scoring with outcome continuations (window={cfg.rl_outcome_rollout_plies}) ...", flush=True)
    graded = [(pos.board, [s.text for s in samples]) for pos, samples in zip(batch, group_samples)]
    diag: list[dict] = []
    scored = rl_env.score_batch_outcome(pool, graded, cfg, engine, greedy, diagnostics=diag)
    diag_by_slot = {(d["pi"], d["ci"]): d for d in diag}

    w = cfg.rl_outcome_weight
    budget = max(1, cfg.rl_outcome_rollout_plies)
    rows: list[dict] = []
    for pi, (pos, samples, group) in enumerate(zip(batch, group_samples, scored)):
        for ci, (s, mr) in enumerate(zip(samples, group)):
            ent = cfg.rl_entropy_coef * _per_token_surprisal(s)
            comp = dict.fromkeys(COMPONENTS, 0.0)
            comp["entropy"] = ent
            if not mr.legal:
                comp["legality"] = -1.0
            else:
                parsed = rl_env._parse_rl_move(s.text, pos.board, cfg)
                pen = rl_env._cot_penalty(s.text, parsed, cfg)
                bon = rl_env._cot_reason_bonus(s.text, cfg)
                d = diag_by_slot.get((pi, ci))
                if d is None:
                    # terminal-immediate candidate: blend skipped, full weight
                    base = mr.reward
                    comp["cp_loss"] = base + pen - bon
                    comp["cot_shaping"] = bon - pen
                else:
                    term = _outcome_term_from_diag(d, budget, cfg)
                    base = (mr.reward - w * term) / (1.0 - w)
                    comp["cp_loss"] = (1.0 - w) * (base + pen - bon)
                    comp["cot_shaping"] = (1.0 - w) * (bon - pen)
                    if d["terminal"]:
                        comp["completion"] = w * term
                    else:
                        comp["survival_forfeit"] = w * term
            comp["total"] = sum(v for k, v in comp.items() if k != "total")
            # exactness check vs the production reward path
            expect = mr.reward + ent
            if abs(comp["total"] - expect) > 1e-6:
                raise AssertionError(
                    f"decomposition drift: {comp['total']:.6f} vs {expect:.6f} (pi={pi} ci={ci})")
            comp["_legal"] = mr.legal
            d = diag_by_slot.get((pi, ci))
            comp["_cont"] = (None if d is None else
                             ("terminal:" + str(d["result"]) if d["terminal"]
                              else "forfeit" if d["forfeited"] else "survived"))
            rows.append(comp)
    return {"ckpt": ckpt_uri, "n": len(rows), "rows": rows}


def summarize(rows: list[dict]) -> dict:
    out = {}
    totals = [r["total"] for r in rows]
    var_total = statistics.pvariance(totals) if len(totals) > 1 else 0.0
    mean_total = statistics.fmean(totals)
    for c in COMPONENTS:
        vals = [r[c] for r in rows]
        cov = (statistics.fmean([(v - statistics.fmean(vals)) * (t - mean_total)
                                 for v, t in zip(vals, totals)])
               if len(vals) > 1 else 0.0)
        out[c] = {
            "mean": statistics.fmean(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals),
            "max": max(vals),
            "var_share": (cov / var_total) if var_total > 0 else float("nan"),
        }
    n = len(rows)
    out["_meta"] = {
        "n": n,
        "legal_rate": sum(1 for r in rows if r["_legal"]) / n,
        "cont_counts": {k: sum(1 for r in rows if r["_cont"] == k)
                        for k in {r["_cont"] for r in rows}},
    }
    return out


def main() -> None:
    with open(STATE) as f:
        state = json.load(f)
    chunks = {c["chunk"]: c for c in state["chunks"]}
    want = [int(a) for a in sys.argv[1:]] or sorted(chunks)
    results = {}
    if os.path.exists(OUT):
        with open(OUT) as f:
            results = json.load(f)
    meter = TokenMeter({})
    with sf.open_engine() as engine, sf.EnginePool(size=CONFIG.rl_score_workers) as pool:
        for ck in want:
            key = f"chunk{ck}"
            if key in results:
                print(f"{key}: already done, skipping")
                continue
            uri = chunks[ck]["ckpt"]
            print(f"=== {key} {chunks[ck]['ckpt_id']} {uri}", flush=True)
            data = decompose_checkpoint(uri, CONFIG, engine, pool, meter)
            data["summary"] = summarize(data["rows"])
            results[key] = data
            with open(OUT + ".tmp", "w") as f:
                json.dump(results, f, indent=1)
            os.replace(OUT + ".tmp", OUT)
            print(json.dumps(data["summary"], indent=2), flush=True)
    print(f"tokens: {meter.as_dict()}", flush=True)


if __name__ == "__main__":
    main()
