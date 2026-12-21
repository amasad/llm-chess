"""Frozen, inference-only conditions and reporting for the native Qwen screen.

Nothing here allocates compute, downloads weights, or imports torch.
"""
from __future__ import annotations

import math
import re
import statistics
from collections import Counter

import chess

NAMESPACE = "qwen38-native"
SEED = 380027
EOS = (248046, 248044)
MOVE = re.compile(r"<move>([a-h][1-8][a-h][1-8][qrbn]?)</move>")
TERSE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?")


def conditions() -> list[dict]:
    result = [
        dict(id="raw_terse_greedy", interface="raw_terse", sampled=False,
             max_new_tokens=8, presence_penalty=0.0),
        dict(id="raw_cot_greedy", interface="raw_cot", sampled=False,
             max_new_tokens=1024, presence_penalty=0.0),
    ]
    for interface, budget in (("native_direct", 128), ("native_thinking", 4096)):
        for sampled in (False, True):
            result.append(dict(
                id=f"{interface}_{'sampled' if sampled else 'greedy'}",
                interface=interface, sampled=sampled, max_new_tokens=budget,
                temperature=(0.7 if interface == "native_direct" else 1.0),
                top_p=(0.8 if interface == "native_direct" else 0.95),
                top_k=20, presence_penalty=1.5 if interface == "native_direct" and sampled else 0.0,
                reasoning_effort="low",
            ))
    return result


SCORING = dict(id="native_legal_argmax", interface="legal_scoring", sampled=False,
               max_new_tokens=0)
CONDITIONS = conditions() + [SCORING]


def committed_move(text: str, interface: str) -> str | None:
    """Only final answers count. Never recover a move from unfinished thinking."""
    if interface == "raw_terse":
        return text.strip() if TERSE.fullmatch(text.strip()) else None
    if interface.startswith("native"):
        for token in ("<|im_end|>", "<|endoftext|>"):
            if text.endswith(token):
                text = text[:-len(token)]
                break
        if interface == "native_thinking":
            if text.count("</think>") != 1:
                return None
            text = text.split("</think>", 1)[1]
        elif "<think>" in text or "</think>" in text:
            return None
        match = MOVE.fullmatch(text.strip())
    else:
        # Raw custom-CoT allows reasoning before ONE final tag, not parser rescue.
        matches = list(MOVE.finditer(text))
        match = matches[0] if len(matches) == 1 and not text[matches[0].end():].strip() else None
    return match.group(1) if match else None


def measure(row: dict, response: dict, condition: dict) -> dict:
    board = chess.Board(row["fen"])
    constrained = condition["interface"] == "legal_scoring"
    move = response.get("argmax_move") if constrained else committed_move(
        response["completion"], condition["interface"])
    legal = move in {m.uci() for m in board.legal_moves}
    values = row["moves"]
    if set(values) != {m.uci() for m in board.legal_moves}:
        raise ValueError("quality labels must cover exactly the legal set")
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite label")
    best = max(values.values())
    regret = best - values[move] if legal else None
    return dict(
        position_id=row["id"], condition=condition["id"],
        constrained=constrained, committed_move=bool(move) if not constrained else None,
        selected_move=move, legal=legal, regret_cp=regret,
        best_move=(regret == 0) if legal else None,
        random_legal_mean_regret_cp=statistics.fmean(best - v for v in values.values()),
        blunder=(regret >= 100) if legal else None,
        severe_blunder=(regret >= 300) if legal else None,
        truncated=response.get("stop_reason") == "length",
        prompt_tokens=response["prompt_tokens"],
        completion_tokens=response["completion_tokens"],
        latency_seconds=response["latency_seconds"],
        **{k: row.get(k) for k in ("phase", "color", "source_game_id")},
    )


def summarize(records: list[dict], *, constrained: bool) -> dict:
    # Transcript measurements retain the original adapter accounting for replay.
    # Legal-set scoring teacher-forces candidates; none of them are generated.
    prompt_tokens = sum(r["prompt_tokens"] for r in records)
    completion_tokens = sum(r["completion_tokens"] for r in records)
    tokens = (
        dict(
            teacher_forced_repeated_prompt_tokens=prompt_tokens,
            teacher_forced_candidate_tokens=completion_tokens,
            completion_tokens=0,
        )
        if constrained else
        dict(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    )
    n = len(records)
    usable = [r for r in records if r["legal"]]
    regrets = [r["regret_cp"] for r in usable]
    latencies = sorted(r["latency_seconds"] for r in records)
    rate = lambda field, rows: sum(bool(r[field]) for r in rows) / len(rows) if rows else None
    return dict(
        positions=n, committed_move_rate=None if constrained else rate("committed_move", records),
        unassisted_legal_rate=None if constrained else len(usable) / n if n else None,
        constrained_selection_legal_rate=len(usable) / n if constrained and n else None,
        quality_denominator="strictly committed legal moves" if not constrained else "legal-set selections",
        quality_count=len(usable), invalid_excluded=n-len(usable),
        mean_regret_cp=statistics.fmean(regrets) if regrets else None,
        median_regret_cp=statistics.median(regrets) if regrets else None,
        best_move_rate=rate("best_move", usable), blunder_rate=rate("blunder", usable),
        severe_blunder_rate=rate("severe_blunder", usable),
        length_limit_rate=rate("truncated", records),
        **tokens,
        mean_latency_seconds=statistics.fmean(latencies) if n else None,
        p95_latency_seconds=latencies[math.ceil(n*.95)-1] if n else None,
        strata=dict(Counter(f"{r.get('phase')}:{r.get('color')}" for r in records)),
        uncertainty="descriptive screen only; not an Elo estimate or promotion gate",
    )


def game_screen(metrics: dict) -> dict:
    """A prespecified rejection screen, not a claim of statistical superiority."""
    reasons = []
    if metrics["positions"] != 120:
        reasons.append("full 120-position screen missing")
    if metrics["quality_count"] < 114:
        reasons.append("fewer than 95% usable selections")
    for key, maximum in (("mean_regret_cp", 150), ("median_regret_cp", 50),
                         ("severe_blunder_rate", .10), ("length_limit_rate", .10),
                         ("p95_latency_seconds", 30)):
        if metrics[key] is None or metrics[key] > maximum:
            reasons.append(f"{key} exceeds {maximum} or is unmeasured")
    return dict(promising=not reasons, reasons=reasons,
                games_authorized=False, training_authorized=False)