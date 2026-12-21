"""
phase_report -- per-phase bench splits and the router handoff check (task #441)
================================================================================

A wide bench reports one blunder rate per arm. That cannot answer either of the
two questions the phase-specialist experiment actually turns on:

1. **Did each specialist beat the generalist inside its own phase?** A router
   can win overall while every specialist is mediocre (or lose overall while one
   specialist is excellent), so the headline number is not enough to decide
   whether to spec a wider specialist set.
2. **Do blunders cluster around a handoff?** Switching weights mid-game is the
   obvious failure mode of routing -- the incoming specialist inherits a
   position the outgoing one steered into, and neither was trained on the seam.
   If routing costs anything, it should show up as a blunder spike within a
   ply or two of the switch.

Both are computed here from the per-move records the benches now persist
(``GameOutcome.move_records``: ply, phase and cp-loss for every model move the
bench graded). No extra games, no extra Stockfish time -- the analyses run off
the archived per-game JSONL of benches that already happened.

Read-only and engine-free: it replays archived move lists with python-chess to
recover each game's phase timeline, exactly like ``bench_forensics`` does for
conversion, so a report can be regenerated for any bench in the archive::

    PYTHONPATH=chess-trainer python -m chess_trainer.phase_report \\
        chess-trainer/artifacts/runs/<bench>.greedy.json.games.archive.jsonl
"""

from __future__ import annotations

import json
import os
import sys

from chess_trainer import game_phase

# How far from a handoff still counts as "near" it. Two plies each side: the
# move the incoming specialist makes on the seam, plus one on either shoulder.
NEAR_HANDOFF_PLIES = 2

BLUNDER_CP = 100
SEVERE_BLUNDER_CP = 300


def _rate(hits: int, n: int) -> float | None:
    return round(hits / n, 4) if n else None


def _empty_bucket() -> dict:
    return {"scored": 0, "blunders": 0, "severe": 0, "cp_loss_sum": 0}


def _add(bucket: dict, cp_loss: int) -> None:
    bucket["scored"] += 1
    bucket["cp_loss_sum"] += cp_loss
    if cp_loss >= BLUNDER_CP:
        bucket["blunders"] += 1
    if cp_loss >= SEVERE_BLUNDER_CP:
        bucket["severe"] += 1


def _summarise(bucket: dict) -> dict:
    n = bucket["scored"]
    return {
        "scored_moves": n,
        "blunders": bucket["blunders"],
        "severe_blunders": bucket["severe"],
        "blunder_rate": _rate(bucket["blunders"], n),
        "severe_blunder_rate": _rate(bucket["severe"], n),
        "mean_cp_loss": round(bucket["cp_loss_sum"] / n, 1) if n else None,
    }


# --------------------------------------------------------------------------- #
# Per-phase split
# --------------------------------------------------------------------------- #
def split_by_phase(games: list[dict]) -> dict:
    """Blunder/cp-loss statistics per phase over a bench half's games.

    ``games`` are per-game records (archived bench JSONL rows or
    ``dataclasses.asdict(GameOutcome)``). Records without ``move_records``
    (benches that predate task #441, or ran with blunder scoring off) are
    counted as skipped rather than silently dropped -- a split computed over
    three games is not a split, and the caller must be able to see that."""
    buckets = {p: _empty_bucket() for p in game_phase.PHASES}
    scored_games = 0
    skipped_games = 0
    for g in games:
        recs = g.get("move_records") or []
        if not recs:
            skipped_games += 1
            continue
        scored_games += 1
        for r in recs:
            phase = r.get("phase")
            if phase not in buckets:
                continue
            _add(buckets[phase], int(r.get("cp_loss", 0)))
    out = {p: _summarise(buckets[p]) for p in game_phase.PHASES}
    out["_meta"] = {
        "games_with_records": scored_games,
        "games_without_records": skipped_games,
        "boundaries": game_phase.boundaries().as_dict(),
    }
    return out


def compare_phase_splits(specialist: dict, generalist: dict, phase: str) -> dict:
    """Did ``specialist`` beat ``generalist`` inside ``phase``?

    The comparison the verdict needs, expressed as deltas on the two axes the
    benches grade (negative = the specialist is better) plus the pooled
    two-proportion noise band on blunder rate, so a 40-move sample cannot be
    read as a result."""
    s, g = specialist.get(phase) or {}, generalist.get(phase) or {}
    sn, gn = s.get("scored_moves") or 0, g.get("scored_moves") or 0
    sb, gb = s.get("blunder_rate"), g.get("blunder_rate")
    out = {
        "phase": phase,
        "specialist_scored_moves": sn,
        "generalist_scored_moves": gn,
        "specialist_blunder_rate": sb,
        "generalist_blunder_rate": gb,
        "blunder_rate_delta": (round(sb - gb, 4) if sb is not None and gb is not None
                               else None),
        "mean_cp_loss_delta": (
            round(s["mean_cp_loss"] - g["mean_cp_loss"], 1)
            if s.get("mean_cp_loss") is not None and g.get("mean_cp_loss") is not None
            else None
        ),
    }
    if sn and gn and sb is not None and gb is not None:
        pooled = (s["blunders"] + g["blunders"]) / (sn + gn)
        se = (pooled * (1 - pooled) * (1 / sn + 1 / gn)) ** 0.5
        out["noise_band"] = round(2 * se, 4)
        delta = out["blunder_rate_delta"]
        out["verdict"] = (
            "beat" if delta is not None and delta <= -2 * se
            else "lose" if delta is not None and delta >= 2 * se
            else "match"
        )
    else:
        out["verdict"] = "insufficient"
    return out


# --------------------------------------------------------------------------- #
# Handoff proximity
# --------------------------------------------------------------------------- #
def handoff_profile(games: list[dict], window: int = NEAR_HANDOFF_PLIES) -> dict:
    """Blunder rate as a function of distance to the nearest phase handoff.

    For each graded model move we recover the game's phase timeline from its
    archived move list, find the plies where the label changes (the plies a
    router would switch weights at), and bucket the move by its signed distance
    to the nearest one. ``near`` pools |distance| <= ``window``; ``far``
    everything else. Games that never change phase are reported separately --
    they contain no handoff and would otherwise dilute ``far``."""
    by_distance: dict[int, dict] = {}
    near, far = _empty_bucket(), _empty_bucket()
    no_handoff = _empty_bucket()
    games_with_handoff = 0
    handoff_count = 0
    for g in games:
        recs = g.get("move_records") or []
        moves = g.get("moves") or []
        if not recs:
            continue
        handoffs = game_phase.handoff_plies(moves)
        if handoffs:
            games_with_handoff += 1
            handoff_count += len(handoffs)
        for r in recs:
            cp = int(r.get("cp_loss", 0))
            d = game_phase.distance_to_handoff(int(r.get("ply", 0)), handoffs)
            if d is None:
                _add(no_handoff, cp)
                continue
            if abs(d) <= window:
                _add(near, cp)
                _add(by_distance.setdefault(d, _empty_bucket()), cp)
            else:
                _add(far, cp)
    out = {
        "window_plies": window,
        "games_with_handoff": games_with_handoff,
        "handoffs": handoff_count,
        "near": _summarise(near),
        "far": _summarise(far),
        "no_handoff_games": _summarise(no_handoff),
        "by_distance": {str(d): _summarise(by_distance[d])
                        for d in sorted(by_distance)},
    }
    nb, fb = out["near"]["blunder_rate"], out["far"]["blunder_rate"]
    if nb is not None and fb is not None and near["scored"] and far["scored"]:
        pooled = ((near["blunders"] + far["blunders"])
                  / (near["scored"] + far["scored"]))
        se = (pooled * (1 - pooled)
              * (1 / near["scored"] + 1 / far["scored"])) ** 0.5
        out["near_minus_far"] = round(nb - fb, 4)
        out["noise_band"] = round(2 * se, 4)
        out["clusters_at_handoff"] = bool(nb - fb >= 2 * se)
    else:
        out["clusters_at_handoff"] = None
    return out


# --------------------------------------------------------------------------- #
# Archive I/O
# --------------------------------------------------------------------------- #
def load_games(path: str) -> list[dict]:
    """Per-game records from an archived bench JSONL ([] when absent).

    The first line is the checkpoint header written by ``campaign_resume``;
    everything after it is one game per line."""
    if not path or not os.path.exists(path):
        return []
    games: list[dict] = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if i == 0 and isinstance(rec, dict) and set(rec) == {"ckpt"}:
                continue
            if isinstance(rec, dict) and "result" in rec:
                games.append(rec)
    return games


def report_for_archives(paths: list[str], window: int = NEAR_HANDOFF_PLIES) -> dict:
    """Split + handoff profile over every game in ``paths`` pooled together."""
    games: list[dict] = []
    for p in paths:
        games.extend(load_games(p))
    return {
        "games": len(games),
        "by_phase": split_by_phase(games),
        "handoff": handoff_profile(games, window=window),
    }


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit(
            "usage: python -m chess_trainer.phase_report "
            "<...games.archive.jsonl> [more files]"
        )
    print(json.dumps(report_for_archives(paths), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
