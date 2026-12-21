"""Find a repeatable *post-guard* mistake before touching Qwen weights.

This is deliberately a rule comparator. A move that drops material may be
excellent. The label comes from a separate search, not from the detector.
Nothing here calls a model service or changes the serving configuration.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import chess

from . import checkpoints, conversion_gate as gate, evaluate

ROOT = gate.DEFAULT_PACK_PATH.parent
RECEIPT = ROOT / "qwen_edit_screen.json"
PLAN = ROOT / "QWEN_EDIT_SCREEN.md"
CHAMPION = "commscale5_sft-3e25da17"
SAMPLER_SHA = "7f53a3fdd40b34b2ccdcd68a4b52454f1baa2f208e13d36945a5bb1ac5d212a7"
LOG_SHA = "a47845415d07208a0a4ae3fe105186566d7e4160142b77619f2d1a80bfd4d461"
INPUTS = {
    PLAN.name: "35226c4c47965376e696b0547570e01f2f4af2dc1aa9c4b52ee699f58d842c52",
    "live_conversion_pack.json": "2140429ef4cce98c00b12be52cfe13a704b5b0f0400c669c1f68b85e1a90fbb1",
    "live_conversion_baseline.json": "34c80d0859b142f53d0872dbbce7c23750517747e208b532a71a9ee39e5827d5",
    "inkling_holdout.jsonl": "8512156db911ce7ecd0fd0515d4f5589099babfeeb4116a4469d561b71c9f308",
    "inkling_qwen_scores.json": "51143c59361c0b83eacdd8ef424e0e83dde19aacc84081f36ff574012f53b25a",
}
VALUES = (0, 1, 3, 3, 5, 9, 0)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def capture(board: chess.Board, move: chess.Move) -> tuple[int, str] | None:
    """Return the largest short material loss and a legal witness, or None.

    A pinned defender isn't necessarily a legal recapturer. Generate the
    moves after each push, rather than using an attack bitboard as a proxy.
    A promotion changes the accounting; skip any branch involving one.
    """
    piece = board.piece_type_at(move.from_square)
    if move.promotion or piece == chess.KING or board.is_en_passant(move):
        return None
    target = chess.BB_SQUARES[move.to_square]
    gain = VALUES[board.piece_type_at(move.to_square) or 0]
    net = VALUES[piece] - gain
    if net < 3:
        return None
    board.push(move)
    try:
        witnesses = []
        for reply in list(board.generate_legal_captures(to_mask=target)):
            if reply.promotion or board.is_en_passant(reply):
                continue
            cost = VALUES[board.piece_type_at(reply.from_square)]
            board.push(reply)
            try:
                back = list(board.generate_legal_captures(to_mask=target))
                if any(m.promotion for m in back):
                    continue
                loss = net - (cost if back else 0)
                if loss >= 3:
                    witnesses.append((loss, reply.uci()))
            finally:
                board.pop()
        return max(witnesses, default=None)
    finally:
        board.pop()


def allowed(b):
    legal = sorted(m.uci() for m in b.legal_moves)
    keep = evaluate.finishing_guard_keep(b, legal)
    return legal if keep is None else [legal[i] for i in keep]


def verify_parent():
    for name, expected in INPUTS.items():
        if sha((ROOT / name).read_bytes()) != expected:
            raise ValueError(f"changed input: {name}")
    baseline = json.loads(gate.DEFAULT_BASELINE_PATH.read_text())
    parent = checkpoints.get_default_checkpoint()
    if (not parent or parent["id"] != CHAMPION or
            sha(parent["sampler_path"].encode()) != SAMPLER_SHA or
            baseline["target"]["checkpoint"]["sampler_path"] != parent["sampler_path"] or
            baseline["policy"] != gate.shipped_policy_stamp()[1]):
        raise ValueError("checkpoint or guard mismatch")
    return parent, baseline


def controls():
    """Re-rank cached scores. Retain even the positions where nothing flips."""
    scored = json.loads((ROOT / "inkling_qwen_scores.json").read_text())
    rows = (ROOT / "inkling_holdout.jsonl").read_text().splitlines()
    if (scored["pack"] != INPUTS["inkling_holdout.jsonl"] or len(rows) != 120
            or sha(scored["path"].encode()) != SAMPLER_SHA or scored["model"] != "Qwen/Qwen3-8B"):
        raise ValueError("unmatched legal vectors")
    results = []
    for i, (raw, r) in enumerate(zip(rows, scored["results"], strict=True)):
        data = json.loads(raw)
        b = gate.board_from_history(data["history"].split())
        scores, labels = r["scores"], data["moves"]
        if (len(b.move_stack) < 12 or b.fen() != data["fen"] or
                set(scores) != set(labels) or set(scores) != {m.uci() for m in b.legal_moves} or
                not all(map(math.isfinite, scores.values())) or max(scores, key=scores.get) != r["pick"]):
            raise ValueError("incomplete scoring record")
        ranked = sorted(allowed(b), key=lambda u: -scores[u])
        moves = [(u, chess.Move.from_uci(u)) for u in ranked]
        # Same late veto as the retired arm, not an additional model.
        broad = next((u for u, m in moves if b.gives_check(m) or
                      not evaluate._move_hangs_piece(b, m)), ranked[0])
        narrow = next((u for u, m in moves if not capture(b, m)), ranked[0])
        best = max(labels.values())
        result = {"row": i, "original": ranked[0], "broad": broad, "narrow": narrow}
        result["loss"] = {k: best-labels[result[k]] for k in ("original", "broad", "narrow")}
        results.append(result)
    return results


def control_totals(rows):
    result = {}
    for arm in ("original", "broad", "narrow"):
        changes = [r["loss"]["original"] - r["loss"][arm] for r in rows]
        result[arm] = dict(flips=sum(r[arm] != r["original"] for r in rows),
                           better=sum(d > 0 for d in changes), worse=sum(d < 0 for d in changes),
                           severe=sum(r["loss"][arm] >= 300 for r in rows),
                           severe_harm=sum(d <= -300 for d in changes),
                           severe_gain=sum(d >= 300 for d in changes))
    return result


def discovery(pack, baseline):
    totals = Counter()
    for r, saved in zip(pack["positions"], baseline["target"]["metrics"]["per_position"], strict=True):
        b = gate.board_from_history(r["history_uci"])
        if (r["id"] != saved["id"] or r["checkpoint_id"] != CHAMPION or
                r["policy"] != pack["positions"][0]["policy"]):
            raise ValueError("different source window")
        for key, u in (("played", r["played_move"]), ("replay", saved["chosen_move"]),
                       ("teacher", r["stockfish_best_move"])):
            totals[key] += int(bool(capture(b, b.parse_uci(u))))
        totals["positions"] += 1
    return dict(totals)


def sample_log(pack):
    """Keep one witness per independent source, with full pre-move history.

    Exclude even late positions that never made it into the failure pack.
    Save only the chess transcript, not player or account identifiers.
    """
    raw = gate.DEFAULT_BENCH_PATH.read_bytes()
    if sha(raw) != LOG_SHA:
        raise ValueError("source log changed; verify saved receipt or use the frozen log")
    policy = pack["positions"][0]["policy"]
    games = [r for r in map(json.loads, raw.splitlines()) if
             r.get("checkpoint_id") == CHAMPION and r.get("policy") == policy and
             r.get("fallback_fired") is False and r["fallback_count"] == 0]
    early, late = games[:-199], games[-199:]
    if (len({r["game_id"] for r in games}) != len(games) or
            not set(pack["holdout"]["game_ids"]) <= {r["game_id"] for r in late}):
        raise ValueError("misaligned source games")
    counts = Counter(matching=len(games), earlier=len(early), late=len(late))
    ends, selected = Counter(), []
    seen_positions, seen_games, seen_lines = set(), set(), set()
    for late_window, group in ((True, late), (False, early)):
        for r in group:
            moves, side = r["moves"], r["our_color"]
            if side not in {"white", "black"} or len(moves) != r["plies"]:
                raise ValueError("incomplete transcript")
            b = chess.Board()
            game = tuple(moves)
            eligible_game = not late_window and r["outcome"] != "abort" and game not in seen_games
            seen_games.add(game)
            found, picked, material = False, False, set()
            for ply, u in enumerate(moves):
                move = b.parse_uci(u)
                if b.turn == (side == "white"):
                    if b.occupied.bit_count() == 3 and (b.queens | b.rooks) & b.occupied_co[b.turn]:
                        material.add("Q" if b.queens else "R")
                    if ply >= 12:
                        if late_window:
                            seen_positions.add(gate.position_fingerprint(b.fen()))
                            seen_lines.add(gate.opponent_line_fingerprint(moves[:ply], side, r["opponent"]))
                        elif r["outcome"] != "abort":
                            counts["decisions"] += 1
                            hit = capture(b, move)
                            if hit:
                                found = True
                                counts["flagged_decisions"] += 1
                                if eligible_game and not picked:
                                    fp = gate.position_fingerprint(b.fen())
                                    line = gate.opponent_line_fingerprint(moves[:ply], side, r["opponent"])
                                    if fp not in seen_positions and line not in seen_lines and u in allowed(b):
                                        picked = True
                                        seen_positions.add(fp)
                                        seen_lines.add(line)
                                        selected.append(dict(history=" ".join(moves[:ply]), played=u,
                                                             material=hit[0], witness=hit[1],
                                                             reply=moves[ply+1] if ply+1 < len(moves) else None,
                                                             outcome=r["outcome"]))
                b.push(move)
            if r["outcome"] != "abort" and not late_window:
                counts["finished_early"] += 1
                counts["games_flagged"] += int(found)
            for k in material:
                ends[k+"_"+r["outcome"]] += 1
    counts["selected"] = len(selected)
    return dict(counts=counts, three_piece=ends), selected
