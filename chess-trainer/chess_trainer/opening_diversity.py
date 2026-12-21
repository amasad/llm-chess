"""Opening-diversity metric: distinct openings across N sampled self-play games.

Task #326's A/B needs a number for "does the openings slice make the model
*know* more openings?" -- strength benches can't see repertoire breadth. This
plays N self-play games (the model against itself, single-sample at the
config's sampled temperature -- the same decoding the sampled bench half
uses), keeps only the first ``OPENING_DIVERSITY_PLIES`` plies, classifies
each line with the ECO catalog, and reports distinct ECO codes / named lines.

Sampling (not argmax) is deliberate: greedy self-play of a deterministic
policy always yields exactly one line, so diversity under sampling measures
what the *model distribution* knows -- the thing training data can move.
Illegal samples just end that game's line early (the prefix still
classifies); no rescue, no fallback moves, since a random-legal move would
fake diversity.

Env::

  OPENING_DIVERSITY_CHECKPOINTS  comma list of checkpoint ids (required)
  OPENING_DIVERSITY_GAMES        30
  OPENING_DIVERSITY_PLIES        16
  OPENING_DIVERSITY_POLICY       sampled (default) | ovar (always-score argmax
                                 with the serving opening-variance knob on --
                                 measures what the SERVING knob alone yields)
  OPENING_DIVERSITY_OUT          chess-trainer/artifacts/runs/opening_diversity.json
"""

from __future__ import annotations

import json
import os
import time

import chess

from chess_trainer import checkpoints, openings
from chess_trainer.config import Config
from chess_trainer.evaluate import _batch_moves

GAMES = int(os.environ.get("OPENING_DIVERSITY_GAMES", "30"))
PLIES = int(os.environ.get("OPENING_DIVERSITY_PLIES", "16"))
POLICY = os.environ.get("OPENING_DIVERSITY_POLICY", "sampled")
OUT = os.environ.get("OPENING_DIVERSITY_OUT",
                     "chess-trainer/artifacts/runs/opening_diversity.json")


def measure(sampling_client, tokenizer, config: Config,
            games: int = GAMES, plies: int = PLIES) -> dict:
    """Play ``games`` sampled self-play openings; return the diversity report."""
    boards = [chess.Board() for _ in range(games)]
    lines: list[list[str]] = [[] for _ in range(games)]
    live = set(range(games))
    if POLICY == "ovar":
        # Serving-knob mode: play each opening with the shipped always-score
        # argmax + opening-variance sampling (exactly what the arena runs).
        from chess_trainer.evaluate import constrained_terse_argmax
        for i in range(games):
            for _ply in range(plies):
                mv = constrained_terse_argmax(
                    sampling_client, boards[i], tokenizer,
                    opening_variance=True)
                lines[i].append(mv.uci())
                boards[i].push(mv)
    else:
        for _ply in range(plies):
            idx = sorted(live)
            if not idx:
                break
            moves = _batch_moves(
                sampling_client, tokenizer, [boards[i] for i in idx], config,
                n_samples=1, temperature=config.eval_sampled_temperature,
            )
            for i, pm in zip(idx, moves):
                if pm.move is None:
                    live.discard(i)  # illegal sample: line ends, still counts
                    continue
                lines[i].append(pm.move.uci())
                boards[i].push(pm.move)

    per_game = []
    for ln in lines:
        hit = openings.classify(ln) if ln else None
        per_game.append({
            "moves": ln,
            "eco": hit[0] if hit else None,
            "name": hit[1] if hit else None,
        })
    ecos = {g["eco"] for g in per_game if g["eco"]}
    names = {g["name"] for g in per_game if g["name"]}
    distinct_lines = {tuple(g["moves"]) for g in per_game if g["moves"]}
    return {
        "games": games,
        "plies": plies,
        "policy": POLICY,
        "temperature": None if POLICY == "ovar" else config.eval_sampled_temperature,
        "distinct_eco_codes": len(ecos),
        "distinct_named_openings": len(names),
        "distinct_move_lines": len(distinct_lines),
        "eco_codes": sorted(ecos),
        "named_openings": sorted(names),
        "per_game": per_game,
    }


def main() -> None:
    ids = [c for c in os.environ.get(
        "OPENING_DIVERSITY_CHECKPOINTS", "").split(",") if c.strip()]
    if not ids:
        raise SystemExit("Set OPENING_DIVERSITY_CHECKPOINTS=id1,id2")
    from chess_trainer.tinker_io import make_service_client

    svc = make_service_client()
    config = Config()
    report: dict = {"ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "checkpoints": {}}
    if os.path.exists(OUT):  # additive across invocations
        try:
            with open(OUT) as f:
                report = json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
    for cid in ids:
        entry = checkpoints.get_checkpoint(cid)
        if entry is None:
            raise SystemExit(f"Unknown checkpoint id {cid!r}")
        client = svc.create_sampling_client(model_path=entry["sampler_path"])
        tok = client.get_tokenizer()
        print(f"[{cid}] playing {GAMES} sampled self-play openings ...")
        res = measure(client, tok, config)
        res["label"] = entry.get("label")
        report["checkpoints"][f"{cid}:{POLICY}" if POLICY != "sampled" else cid] = res
        print(f"[{cid}] distinct ECO codes: {res['distinct_eco_codes']}  "
              f"named: {res['distinct_named_openings']}  "
              f"lines: {res['distinct_move_lines']} / {GAMES}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
