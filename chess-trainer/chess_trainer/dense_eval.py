"""
dense_eval -- the enumeration-accuracy eval axis
================================================

A NEW benchmark axis for dense enumerate-and-score checkpoints: how well does
the model's *generated legal-move list* match python-chess's true legal set?
Reported as per-position precision/recall (plus exact-set rate and trace
hygiene), and kept STRICTLY SEPARATE from the greedy/sampled legality and
completion numbers -- enumeration accuracy is never merged into legality.

Also measures the cost of the dense trace: median completion tokens per move
decision (dense CoT is expected ~10x the terse format; it must stay far below
the native-thinking budget).

Held-out positions come from a DIFFERENT ChessBench shard than the training
corpus (shard 1 vs shard 0), so the eval never scores memorized prompts.
"""

from __future__ import annotations

import os
import statistics
from dataclasses import dataclass, field

import chess

from chess_trainer import chess_core
from chess_trainer.config import Config, CONFIG
from chess_trainer.provider_io import batch_sample_moves, encode, make_sampling_params

# Held out from training by construction: the corpus streams shard 0.
DEFAULT_ENUM_EVAL_URL = (
    "https://storage.googleapis.com/searchless_chess/data/train/"
    "action_value-00001-of-02148_data.bag"
)


def eval_positions(n: int, source: str | None = None) -> list[chess.Board]:
    """``n`` unique held-out positions (deduped FENs, non-terminal)."""
    from chess_trainer.value_data_pipeline import stream_chessbench_records

    source = source or os.environ.get("DENSE_ENUM_EVAL_URL", DEFAULT_ENUM_EVAL_URL)
    boards: list[chess.Board] = []
    seen: set[str] = set()
    for fen, _mv, _wp in stream_chessbench_records(source):
        if fen in seen:
            continue
        seen.add(fen)
        b = chess.Board(fen)
        if b.is_game_over():
            continue
        boards.append(b)
        if len(boards) >= n:
            break
    return boards


@dataclass
class EnumerationReport:
    """Aggregate of the enumeration-accuracy eval (one greedy trace/position)."""

    positions: int = 0
    precisions: list[float] = field(default_factory=list)
    recalls: list[float] = field(default_factory=list)
    exact_sets: int = 0
    parseable_finals: int = 0        # traces with a <move> tag
    legal_finals: int = 0            # final move legal on the board
    argmax_consistent: int = 0       # final == the trace's own argmax
    malformed_line_total: int = 0
    line_total: int = 0
    completion_tokens: list[int] = field(default_factory=list)

    def as_metrics(self) -> dict:
        n = max(self.positions, 1)
        med_tokens = (
            statistics.median(self.completion_tokens) if self.completion_tokens else 0
        )
        return {
            "positions": self.positions,
            "list_precision": round(sum(self.precisions) / n, 4),
            "list_recall": round(sum(self.recalls) / n, 4),
            "exact_set_rate": round(self.exact_sets / n, 4),
            "final_tag_rate": round(self.parseable_finals / n, 4),
            "final_legal_rate": round(self.legal_finals / n, 4),
            "final_argmax_rate": round(self.argmax_consistent / n, 4),
            "malformed_line_rate": round(
                self.malformed_line_total / max(self.line_total, 1), 4
            ),
            "median_completion_tokens": med_tokens,
        }


def run_enumeration_eval(
    sampling_client,
    tokenizer,
    config: Config = CONFIG,
    boards: list[chess.Board] | None = None,
) -> EnumerationReport:
    """Greedy-decode one dense trace per position and grade the enumeration.

    Precision = |listed ∩ legal| / |listed unique|; recall = |listed ∩ legal|
    / |legal|. The final committed move is graded separately (tag present,
    legal, and equal to the trace's own argmax) -- these are trace-hygiene
    numbers, NOT the completion-benchmark legality axis."""
    boards = boards if boards is not None else eval_positions(config.dense_enum_positions)
    prompts = [chess_core.render_dense_prompt(b) for b in boards]
    sp = make_sampling_params(config, temperature=0.0, cot=True)
    batches = batch_sample_moves(sampling_client, tokenizer, prompts, 1, sp)

    rep = EnumerationReport()
    for board, samples in zip(boards, batches):
        text = samples[0].text if samples else ""
        trace = chess_core.parse_dense_trace(text)
        legal = {m.uci() for m in board.legal_moves}
        listed = trace.listed_ucis
        inter = listed & legal
        rep.positions += 1
        rep.precisions.append(len(inter) / len(listed) if listed else 0.0)
        rep.recalls.append(len(inter) / len(legal) if legal else 0.0)
        if listed == legal and len(trace.moves) == len(legal):
            rep.exact_sets += 1
        rep.malformed_line_total += trace.malformed_lines
        rep.line_total += len(trace.moves) + trace.malformed_lines
        if trace.final_uci:
            rep.parseable_finals += 1
            if trace.final_uci in legal:
                rep.legal_finals += 1
            if trace.moves and trace.final_uci == chess_core.dense_argmax(trace.moves):
                rep.argmax_consistent += 1
        rep.completion_tokens.append(len(encode(tokenizer, text)))
    return rep


def terse_tokens_per_move(tokenizer) -> int:
    """The terse baseline's tokens-per-move-decision (a constant: one move)."""
    return len(encode(tokenizer, " e2e4\n"))
