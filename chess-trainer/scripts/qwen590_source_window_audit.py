#!/usr/bin/env python3
"""Task-590 bounded, offline audit of retained chess training-source windows.

By default, verify the retained single-run receipt without starting any engine.
Selection and receipt aggregation are deterministic; the original time-limited
Stockfish measurement is NOT reproducible byte-for-byte. An explicit
--adjudicate with a new --output performs a new measurement, not a reproduction.
This script never downloads/builds data or calls a model provider.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import heapq
import json
import statistics
import time
from pathlib import Path

import chess
import chess.engine
import chess.syzygy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = PROJECT_ROOT / "docs/research/qwen590_source_window_results.json"
RECEIPT_ROWS_SHA256 = "80bc0aa2551dc7d9b3659a83e9b8c5d0e152ad628638fed02731cfac6c443c87"
PREREGISTRATION = {
    "version": "qwen590-source-window-audit/1",
    "endgame_candidate_window": "first 20,000 nonblank rows",
    "endgame_sample_n": 48,
    "selection": "48 smallest SHA256('qwen590-v1|' + one_based_line + '|' + fen)",
    "stockfish": {
        "single_worker": True,
        "threads": 1,
        "hash_mb": 64,
        "limit_seconds_per_position": 1.5,
        "total_wall_cap_seconds": 110.0,
        "multipv": "all legal moves",
        "fresh_context": "ucinewgame and isready before every position",
    },
    "tracked_proxy_sample_n_each": 24,
    "tracked_proxy_selection": "24 smallest SHA256('qwen590-proxy-v1|' + line + '|' + fen)",
    "metrics": [
        "target legality and tablebase WDL optimality; signed child DTZ diagnostic only",
        "number of WDL-equivalent alternative-good moves",
        "finite-search target rank and cp margin from finite MultiPV",
        "piece-count/material/side/WDL mix",
        "history availability and duplicate FEN exposure",
    ],
}

EXPECTED_ENDGAME_SHA256 = "9ec95c17c9e6235d263177964f6a508f59c6d93c3e39b81c1c15e20bf01db1f6"
EXPECTED_ENDGAME_PREFIX_20000_SHA256 = "403bb254c7e7b45d250ba21bf2b744f60cbd4774f03c8fcb280469bae7254b84"
INCUMBENT_INVENTORY = {
    "checkpoint": "commscale5_sft-3e25da17",
    "parent": "commscale_sft-bf6c5d9c",
    "general_registry_key": "public_eval_d20_47906b2b",
    "general_consumed_interval": [36_920_000, 38_920_000],
    "general_trained_terse_interval": [36_920_000, 38_760_000],
    "general_trained_rows": 1_840_000,
    "general_min_depth": 20,
    "dedicated_endgame_rows": 0,
    "cot_registry_key": "commentary_cot_cp15_v5",
    "cot_rows": 160_000,
    "cot_registry_rows": 162_687,
    "cot_teacher_depth": 12,
    "cot_max_cp_loss": 15,
    "local_exact_window_bodies": False,
    "compact_exact_window_excerpt_found": False,
}
TABLEBASE_INVENTORY = {
    "path": "artifacts/syzygy",
    "files": 290,
    "bytes": 983_957_920,
    "identity_method": "SHA256(sorted NUL-delimited relative-filename/byte-size pairs)",
    "identity_sha256": "7bc2e33b151322f21ca62fbb1a82ce391f65329e99d5df93a3fa3ec1c1fbbc7c",
    "probe_transport": "local python-chess Syzygy; no network",
}
PROXY_WARNING = (
    "Compact rehearsal supply, not the archived commscale5 source interval. "
    "Reward is a retained acceptance score, not a move margin or teacher depth."
)
LIMITATIONS = [
    "The incumbent commscale5 terse [36,920,000,38,920,000) source object and commentary_cot_cp15_v5 object are registered but unavailable locally; this run did not download multi-GB objects. Its fixed-budget swap means 1,840,000 terse rows and 160,000 CoT rows were trained.",
    "The retained endgame schema has FEN/target only: no original per-move score, teacher depth, source game, or lineage ID. It is synthetic Syzygy data, so engine depth is inapplicable.",
    "The deterministic sample is from the first 20,000 rows, not a uniform sample of all 816,000 rows; generator ordering and seed may bias the mix.",
    "Stockfish MultiPV uses a finite 1.5-second search. Rank/margins are diagnostic and uncertain, especially for tablebase-equivalent moves; disagreement is not labeled error.",
    "WDL-equivalent means outcome-preserving under Syzygy, not equally fast or equally easy to learn. DTZ depends on the 50-move counter.",
    "Legality is reported only as a schema check and is not treated as target quality.",
    "The two compact rehearsal files are lineage proxies, not evidence about the exact archived commscale5 source interval.",
]


def _resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def summarize_rows(rows: list[dict]) -> dict:
    """Recompute the original receipt aggregates, with no engine or source IO."""
    margins = [r["sf_margin_cp"] for r in rows if r["sf_margin_cp"] is not None]
    return {
        "unique_fens": len({r["fen"] for r in rows}),
        "wdl_optimal_targets": sum(r["tb_target_wdl_optimal"] for r in rows),
        "targets_sf_rank1": sum(r["sf_target_rank"] == 1 for r in rows),
        "sf_margin_cp_median": statistics.median(margins) if margins else None,
        "sf_margin_cp_mean": statistics.fmean(margins) if margins else None,
        "positions_with_wdl_equivalent_alternative": sum(
            r["tb_wdl_equivalent_move_count"] > 1 for r in rows
        ),
        "side_counts": dict(collections.Counter(r["side"] for r in rows)),
        "piece_counts": dict(collections.Counter(str(r["pieces"]) for r in rows)),
        "root_wdl_counts": dict(collections.Counter(str(r["tb_root_wdl"]) for r in rows)),
        "material_counts": dict(collections.Counter(r["material"] for r in rows)),
    }


def verify_receipt(receipt: dict) -> dict:
    """Authenticate observations and recompute all narrative finite-search counts.

    This verifies the archived measurement, not repeatability of the search or
    independent correctness of the teacher. Never starts Stockfish or Syzygy.
    """
    rows = receipt["rows"]
    digest = hashlib.sha256(json.dumps(
        rows, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    if digest != RECEIPT_ROWS_SHA256:
        raise ValueError("Retained observation hash mismatch")
    if summarize_rows(rows) != receipt["endgame_findings"]:
        raise ValueError("Receipt aggregates disagree with retained observations")
    if receipt["execution"]["completed_rows"] != len(rows):
        raise ValueError("Receipt row count mismatch")
    for row in rows:
        board = chess.Board(row["fen"])
        if chess.Move.from_uci(row["target"]) not in board.legal_moves:
            raise ValueError("Receipt contains an illegal target")
        if row["tb_target_wdl_optimal"] != (row["tb_target_wdl"] == row["tb_best_wdl"]):
            raise ValueError("Receipt WDL flag inconsistent with retained values")
        if row["sf_margin_cp"] != row["sf_best_cp"] - row["sf_target_cp"]:
            raise ValueError("Receipt regret inconsistent with retained scores")
    margins = [r["sf_margin_cp"] for r in rows]
    non_sentinel = [v for v in margins if v < 90_000]
    return {
        "kind": "verified_single_run_receipt",
        "new_engine_calls": 0,
        "rows_sha256": digest,
        "findings": summarize_rows(rows),
        "finite_search_receipt_details": {
            "within_10cp": sum(v <= 10 for v in margins),
            "within_50cp": sum(v <= 50 for v in margins),
            "sentinel_gap_ge_90000cp": sum(v >= 90_000 for v in margins),
            "non_sentinel_mean_cp": statistics.fmean(non_sentinel),
            "non_sentinel_median_cp": statistics.median(non_sentinel),
            "non_sentinel_max_cp": max(non_sentinel),
        },
    }


def static_metadata(full_hash: str, prefix_hash: str) -> dict:
    """Deterministic report metadata, independently testable without an engine."""
    return {
        "incumbent_inventory": INCUMBENT_INVENTORY,
        "source": {
            "path": "artifacts/cache/endgame_seed1022_wb0.750.jsonl",
            "full_sha256": full_hash,
            "sampled_prefix_rows": 20000,
            "sampled_prefix_sha256": prefix_hash,
            "full_sha256_verified_before_adjudication": True,
            "sampled_prefix_sha256_revalidated_post_run": True,
            "registry_rows": 816000,
            "bounded_candidate_rows_read": 20000,
            "raw_teacher_fields_retained": [],
        },
        "tablebase_inventory": TABLEBASE_INVENTORY,
        "limitations": LIMITATIONS,
    }


def _select(
    path: Path, limit: int, count: int, salt: str, *, hash_full_file: bool = False
) -> tuple[list[tuple[int, dict]], str, str | None]:
    """Select from a bounded prefix and hash those exact bytes in one pass.

    For the endgame source ``hash_full_file`` continues streaming (without
    parsing) after the candidate window.  Thus reproduction binds both the
    sampled prefix and full local object without reading the large file twice.
    """
    heap: list[tuple[int, int, dict]] = []
    prefix_digest = hashlib.sha256()
    full_digest = hashlib.sha256() if hash_full_file else None
    with path.open("rb") as handle:
        seen = 0
        for line_no, raw_line in enumerate(handle, 1):
            if full_digest is not None:
                full_digest.update(raw_line)
            if seen >= limit:
                continue
            line = raw_line.decode("utf-8")
            if not line.strip():
                continue
            seen += 1
            prefix_digest.update(raw_line)
            row = json.loads(line)
            key = int(hashlib.sha256(
                f"{salt}|{line_no}|{row['fen']}".encode()
            ).hexdigest(), 16)
            item = (-key, line_no, row)
            if len(heap) < count:
                heapq.heappush(heap, item)
            elif key < -heap[0][0]:
                heapq.heapreplace(heap, item)
    return (
        sorted(((line_no, row) for _, line_no, row in heap), key=lambda x: x[0]),
        prefix_digest.hexdigest(),
        full_digest.hexdigest() if full_digest is not None else None,
    )


def _material(board: chess.Board) -> str:
    names = {1: "P", 2: "N", 3: "B", 4: "R", 5: "Q"}
    parts = []
    for color in (chess.WHITE, chess.BLACK):
        side = "".join(
            names[piece_type] * len(board.pieces(piece_type, color))
            for piece_type in range(5, 0, -1)
        ) or "-"
        parts.append("K" + side)
    return "v".join(parts)


def _history_from_prompt(prompt: str) -> list[str] | None:
    marker = "Moves so far: "
    if marker not in prompt:
        return None
    value = prompt.split(marker, 1)[1].splitlines()[0].strip()
    return [] if value == "(none)" else value.split()


def _proxy_summary(path: Path) -> tuple[dict, list[dict]]:
    selected, _, _ = _select(
        path, 1000, PREREGISTRATION["tracked_proxy_sample_n_each"],
        "qwen590-proxy-v1"
    )
    all_fens: list[str] = []
    legal = 0
    plies: list[int] = []
    pieces: list[int] = []
    rewards: list[float] = []
    sample = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            board = chess.Board(row["fen"])
            move = chess.Move.from_uci(row["move"])
            all_fens.append(board.fen())
            legal += int(move in board.legal_moves)
            history = _history_from_prompt(row.get("prompt", ""))
            if history is not None:
                plies.append(len(history))
            pieces.append(len(board.piece_map()))
            rewards.append(float(row["reward"]))
    for line_no, row in selected:
        board = chess.Board(row["fen"])
        sample.append({
            "source": path.name,
            "line": line_no,
            "fen": row["fen"],
            "target": row["move"],
            "reward": row["reward"],
            "history_plies": len(_history_from_prompt(row.get("prompt", "")) or []),
            "pieces": len(board.piece_map()),
        })
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(all_fens),
        "unique_fens": len(set(all_fens)),
        "legal_targets": legal,
        "history_plies": {"min": min(plies), "median": statistics.median(plies), "max": max(plies)},
        "piece_count": {"min": min(pieces), "median": statistics.median(pieces), "max": max(pieces)},
        "retained_reward": {
            "min": min(rewards),
            "median": statistics.median(rewards),
            "mean": statistics.fmean(rewards),
        },
        "warning": PROXY_WARNING,
    }, sample


def run(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    source = _resolve(args.endgame)
    chosen, prefix_hash, full_hash = _select(
        source, 20_000, PREREGISTRATION["endgame_sample_n"], "qwen590-v1",
        hash_full_file=True,
    )
    if prefix_hash != EXPECTED_ENDGAME_PREFIX_20000_SHA256:
        raise SystemExit(
            "sampled evidence prefix changed: "
            f"{prefix_hash} != {EXPECTED_ENDGAME_PREFIX_20000_SHA256}"
        )
    if full_hash != EXPECTED_ENDGAME_SHA256:
        raise SystemExit(
            f"endgame source changed: {full_hash} != {EXPECTED_ENDGAME_SHA256}"
        )
    syzygy = _resolve(args.syzygy)
    stockfish = _resolve(args.stockfish)
    engine_hash = hashlib.sha256(stockfish.read_bytes()).hexdigest()
    rows = []
    timed_out = False

    with chess.syzygy.open_tablebase(str(syzygy)) as tb, \
            chess.engine.SimpleEngine.popen_uci(str(stockfish), timeout=5.0) as engine:
        engine.configure({"Threads": 1, "Hash": 64})
        engine_name = engine.id.get("name")
        for line_no, row in chosen:
            elapsed = time.monotonic() - started
            if elapsed + 2.0 >= PREREGISTRATION["stockfish"]["total_wall_cap_seconds"]:
                timed_out = True
                break
            board = chess.Board(row["fen"])
            target = chess.Move.from_uci(row["best_move"])
            move_values = []
            for move in list(board.legal_moves):
                board.push(move)
                try:
                    move_values.append((move.uci(), -tb.probe_wdl(board), -tb.probe_dtz(board)))
                finally:
                    board.pop()
            best_wdl = max(v[1] for v in move_values)
            target_tb = next(v for v in move_values if v[0] == target.uci())
            # A fresh game command prevents hash/history carry-over between sampled roots.
            engine.protocol.send_line("ucinewgame")
            engine.ping()
            # python-chess adds this protocol timeout to the finite search
            # limit. Keep the operation bounded by the preregistered remainder.
            remaining = PREREGISTRATION["stockfish"]["total_wall_cap_seconds"] - (
                time.monotonic() - started
            )
            engine.timeout = max(0.1, min(5.0, remaining - 1.5))
            infos = engine.analyse(
                board,
                chess.engine.Limit(time=PREREGISTRATION["stockfish"]["limit_seconds_per_position"]),
                multipv=len(move_values),
            )
            scored = []
            for info in infos:
                if not info.get("pv"):
                    continue
                scored.append({
                    "move": info["pv"][0].uci(),
                    "cp": info["score"].pov(board.turn).score(mate_score=100_000),
                    "depth": info.get("depth"),
                    "seldepth": info.get("seldepth"),
                    "nodes": info.get("nodes"),
                })
            scored.sort(key=lambda x: x["cp"], reverse=True)
            sf_target = next((x for x in scored if x["move"] == target.uci()), None)
            rows.append({
                "source_line": line_no,
                "fen": row["fen"],
                "target": target.uci(),
                "side": "white" if board.turn else "black",
                "pieces": len(board.piece_map()),
                "material": _material(board),
                "legal_moves": len(move_values),
                "history_available": _history_from_prompt(row.get("prompt", "")) is not None,
                "history_plies": len(_history_from_prompt(row.get("prompt", "")) or []),
                "tb_root_wdl": tb.probe_wdl(board),
                "tb_target_wdl": target_tb[1],
                "tb_target_dtz": target_tb[2],
                "tb_best_wdl": best_wdl,
                "tb_target_wdl_optimal": target_tb[1] == best_wdl,
                "tb_wdl_equivalent_move_count": sum(v[1] == best_wdl for v in move_values),
                "sf_target_rank": (
                    next(i + 1 for i, x in enumerate(scored) if x["move"] == target.uci())
                    if sf_target else None
                ),
                "sf_target_cp": sf_target["cp"] if sf_target else None,
                "sf_best_cp": scored[0]["cp"] if scored else None,
                "sf_margin_cp": (
                    scored[0]["cp"] - sf_target["cp"] if scored and sf_target else None
                ),
                "sf_depth_min": min((x["depth"] for x in scored if x["depth"] is not None), default=None),
                "sf_depth_max": max((x["depth"] for x in scored if x["depth"] is not None), default=None),
                "sf_nodes_total": sum(x["nodes"] or 0 for x in scored),
            })

    proxy_summaries, proxy_sample = [], []
    for proxy in args.proxy:
        summary, sample = _proxy_summary(_resolve(proxy))
        proxy_summaries.append(summary)
        proxy_sample.extend(sample)
    summary = {
        "preregistration": PREREGISTRATION,
        **static_metadata(full_hash, prefix_hash),
        "engine": {
            "name": engine_name,
            "path": str(stockfish),
            "sha256": engine_hash,
            "settings": PREREGISTRATION["stockfish"],
        },
        "execution": {
            "completed_rows": len(rows),
            "wall_seconds": time.monotonic() - started,
            "stopped_for_wall_cap": timed_out,
        },
        "endgame_findings": summarize_rows(rows),
        "tracked_proxy_findings": proxy_summaries,
        "rows": rows,
        "proxy_sample": proxy_sample,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adjudicate", action="store_true",
                        help="New time-limited engine measurement; NOT an exact replay")
    parser.add_argument("--endgame", default="artifacts/cache/endgame_seed1022_wb0.750.jsonl")
    parser.add_argument("--syzygy", default="artifacts/syzygy")
    parser.add_argument("--stockfish", default="/nix/store/l4y0zjkvmnbqwz8grmb34d280n599i75-stockfish-17/bin/stockfish")
    parser.add_argument("--proxy", action="append", default=[
        "artifacts/rehearsal_scale10m_n1000_cp40.jsonl",
        "artifacts/rehearsal_vote11_n1000_cp40.jsonl",
    ])
    parser.add_argument("--output", help="Required new file for --adjudicate; never overwrite the receipt")
    args = parser.parse_args()
    if not args.adjudicate:
        if args.output:
            parser.error("--output is only for a new --adjudicate measurement")
        print(json.dumps(verify_receipt(json.loads(RECEIPT_PATH.read_text())),
                         indent=2, sort_keys=True, allow_nan=False))
        return
    if not args.output:
        parser.error("--adjudicate requires a new --output path")
    output = _resolve(args.output)
    if output.resolve() == RECEIPT_PATH.resolve() or output.exists():
        parser.error("New measurements must not overwrite retained evidence")
    result = run(args)
    with output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": args.output, **result["execution"]}, sort_keys=True))


if __name__ == "__main__":
    main()