"""
search -- two-ply lookahead with the model as its own opponent
=============================================================

Task #439. The serving path has always been strictly one ply: echo-score every
legal move, play the argmax. This module adds the first ply of lookahead the
project has ever run, and it uses **no evaluator but the model itself** -- no
Stockfish, no material count, no piece-square tables at the leaf. Design and
pre-registered floors: ``docs/research/SEARCH_TWO_PLY_DESIGN.md``.

The leaf value
--------------
A policy model has no value head, and total logprobs are not comparable across
prompts, so there is no scalar "how good is this position" to minimax over.
What *is* available is the shape of the model's own policy in the resulting
position -- the model, playing the opponent, tells us how decisively it wants
to answer. Hang a queen and that answer is sharp; play something safe and it
is spread over several plausible replies. So, with ``d(m)`` the root deficit
(0 for the one-ply argmax) and ``r₁ … r_n`` the opponent's replies ranked by
the same model::

    threat(m) = <one of THREAT_VARIANTS, over the opponent's reply scores>
    V(m)      = -d(m) - lambda * threat(m)          # play argmax V

Both default terms are nats of the same model, so ``lambda = 1`` is the
natural default and ``lambda = 0`` reproduces the shipped one-ply argmax
exactly -- the null arm lives inside the parameter space.

Terminal leaves: our move mating wins outright; a terminal draw or a single
forced reply carries ``threat = 0`` (the opponent expressed no preference, so
there is no information -- guessing a value for a draw would need the
evaluator this lane is not allowed to have).

Everything is behind ``ENGINE_SEARCH=1`` (default off), bounded by a wall
clock and a scoring-call ceiling, and falls back to the plain one-ply pick on
any budget overrun or error. Search may lose Elo; it must never stall a game.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Sequence

import chess

# A move scorer: position -> (legal moves in sorted order, total logprobs).
# ``evaluate.score_legal_moves`` bound to a client is the production one; the
# tests and the Stage-0 probe pass their own.
Scorer = Callable[[chess.Board], tuple[list[str], list[float]]]

WIN_VALUE = float("inf")


# --------------------------------------------------------------------------- #
# Flags
# --------------------------------------------------------------------------- #
def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0", "false", "no", "off", "",
    )


def search_enabled() -> bool:
    """Is two-ply search active? Default **off**: it ships behind a flag in
    task #439 regardless of the ladder result."""
    return _flag("ENGINE_SEARCH", "0")


@dataclass(frozen=True)
class SearchKnobs:
    # K=4 / lambda=1.0 / margin_topj is the configuration the Stage-0 offline
    # simulation selected and the ladder A/B actually rated; the defaults are
    # kept in step with it so flipping the flag ships a measured policy.
    candidates: int = 4        # K: root candidates expanded
    replies: int = 4           # j: reply shortlist the value aggregates over
    lam: float = 1.0           # threat weight (0 == the one-ply policy)
    variant: str = "margin_topj"
    budget_s: float = 20.0     # per-move wall clock; 0 disables the clock
    max_calls: int = 400       # per-move scoring-call ceiling
    concurrency: int = 3       # candidate expansions in flight


def search_knobs() -> SearchKnobs:
    """Live knobs from the environment (see the design doc's table)."""
    return SearchKnobs(
        candidates=max(1, int(os.environ.get("ENGINE_SEARCH_CANDIDATES", "4"))),
        replies=max(2, int(os.environ.get("ENGINE_SEARCH_REPLIES", "4"))),
        lam=float(os.environ.get("ENGINE_SEARCH_LAMBDA", "1.0")),
        variant=os.environ.get("ENGINE_SEARCH_VARIANT", "margin_topj").strip(),
        budget_s=float(os.environ.get("ENGINE_SEARCH_BUDGET_S", "20")),
        max_calls=int(os.environ.get("ENGINE_SEARCH_MAX_CALLS", "400")),
        concurrency=max(1, int(os.environ.get("ENGINE_SEARCH_CONCURRENCY", "3"))),
    )


def search_policy_label(knobs: SearchKnobs | None = None) -> str:
    """Suffix appended to the shipped-policy label when search is on.

    Policy labels gate rating comparability: a ladder rung played under
    search must never be merged with a one-ply rung, so the label has to
    change with every knob that changes which move gets played.

    Empty while the ensemble (task #440) is on: the picker skips search in
    that case, so naming it here would label a rating for a policy that never
    played."""
    from chess_trainer import ensemble

    if not search_enabled() or ensemble.ensemble_enabled():
        return ""
    k = knobs or search_knobs()
    return (f" + 2-ply self-search(K={k.candidates}, j={k.replies}, "
            f"lambda={k.lam:g}, {k.variant})")


# --------------------------------------------------------------------------- #
# Threat variants -- the pre-listed family (design doc section 2)
# --------------------------------------------------------------------------- #
def _softmax(scores: Sequence[float]) -> list[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def threat_terms(reply_scores: Sequence[float], *, replies: int,
                 gives_check: bool,
                 reply_ucis: Sequence[str] | None = None,
                 recapture_square: int | None = None) -> dict[str, float]:
    """Every pre-listed threat variant for one expanded candidate.

    ``reply_scores`` are the opponent's total completion logprobs (any order).
    All variants are computed together because they are free once the replies
    are scored, and the Stage-0 probe compares them on identical data.

    ``recapture_square`` is the candidate move's destination square **iff the
    candidate was a capture** (else ``None``), and ``reply_ucis`` are the
    opponent's moves aligned with ``reply_scores``. Together they feed
    ``margin_top2_recapture_exempt`` (task #448): a forced or near-forced
    recapture makes the reply distribution extremely sharp, and every
    sharpness-based variant reads that as danger -- which is how search talked
    the engine out of ~30% of its captures. The exempt variant measures the
    margin over the replies that are *not* recaptures on that square, so the
    sharpness a routine exchange forces is discounted while any real threat
    (a strong non-recapture reply standing clear of the rest) still counts.
    Any reply landing on the square our capture just occupied necessarily
    takes the piece we moved there, so a destination-square match is a
    recapture test that needs no board.
    """
    s = sorted(reply_scores, reverse=True)
    n = len(s)
    if n < 2:
        # A forced reply is not a threat: the opponent expressed no preference.
        return {name: 0.0 for name in THREAT_VARIANTS}
    top2 = s[0] - s[1]
    j = min(max(replies, 2), n)
    topj = s[0] - (sum(s[1:j]) / (j - 1))
    p = _softmax(s)
    entropy = -sum(pi * math.log(pi) for pi in p if pi > 0.0)

    recap_exempt = top2
    if recapture_square is not None and reply_ucis is not None:
        sq = chess.square_name(recapture_square)
        non_recap = sorted(
            (sc for u, sc in zip(reply_ucis, reply_scores)
             if u[2:4] != sq),
            reverse=True,
        )
        recap_exempt = (non_recap[0] - non_recap[1]
                        if len(non_recap) >= 2 else 0.0)

    return {
        "margin_top2": top2,
        "margin_topj": topj,
        "peak": p[0],
        "neg_entropy": 1.0 - entropy / math.log(n),
        "margin_top2_check_exempt": 0.0 if gives_check else top2,
        "margin_top2_recapture_exempt": recap_exempt,
    }


THREAT_VARIANTS = (
    "margin_top2",
    "margin_topj",
    "peak",
    "neg_entropy",
    "margin_top2_check_exempt",
    "margin_top2_recapture_exempt",
)


def candidate_value(root_deficit: float, threat: float, lam: float) -> float:
    """``V(m) = -d(m) - lambda * threat(m)``. Higher is better."""
    return -root_deficit - lam * threat


# --------------------------------------------------------------------------- #
# Expansion
# --------------------------------------------------------------------------- #
@dataclass
class Expansion:
    """One root candidate expanded a ply, with the leaf evidence."""

    uci: str
    index: int                       # index into the (guard-kept) root list
    root_score: float
    terminal: str | None = None      # "checkmate" | "draw" | None
    gives_check: bool = False
    n_replies: int = 0
    calls: int = 0
    threats: dict[str, float] = field(default_factory=dict)
    best_reply: str | None = None

    def threat(self, variant: str) -> float:
        return self.threats.get(variant, 0.0)


@dataclass
class SearchTelemetry:
    searched: bool = False
    expanded: int = 0
    calls: int = 0
    seconds: float = 0.0
    reason: str = ""
    values: list[float] = field(default_factory=list)


def expand_candidate(board: chess.Board, uci: str, index: int,
                     root_score: float, scorer: Scorer, *,
                     replies: int) -> Expansion:
    """Push ``uci``, let the model rate the opponent's replies, and reduce
    them to the threat terms. ``board`` is copied, never mutated."""
    # Copy WITH the move stack. render_prompt rebuilds "Moves so far: ..." from
    # board.move_stack, so a stack=False copy would score every reply under a
    # "Moves so far: (none)" prompt -- a prompt shape the engine never uses in
    # play, and one whose damage is invisible to a probe run on bare FENs
    # (those have no history on either side). Copying the stack costs nothing
    # next to a model call.
    child = board.copy()
    move = chess.Move.from_uci(uci)
    is_capture = board.is_capture(move)
    child.push(move)
    exp = Expansion(uci=uci, index=index, root_score=root_score,
                    gives_check=child.is_check())
    if child.is_checkmate():
        exp.terminal = "checkmate"
        return exp
    if child.is_game_over(claim_draw=True):
        # Stalemate / insufficient material / claimable draw. Neutral: whether
        # a draw is good news depends on a position value we are not allowed
        # to have here, so it neither attracts nor repels. The draw guard
        # (which does know we are winning on material) already handles the
        # case that matters.
        exp.terminal = "draw"
        return exp
    reply_ucis, reply_scores = scorer(child)
    exp.calls = len(reply_ucis)
    exp.n_replies = len(reply_ucis)
    if reply_ucis:
        exp.best_reply = reply_ucis[max(
            range(len(reply_scores)), key=lambda i: reply_scores[i]
        )]
    exp.threats = threat_terms(
        reply_scores, replies=replies, gives_check=exp.gives_check,
        reply_ucis=reply_ucis,
        recapture_square=move.to_square if is_capture else None,
    )
    return exp


def expand_root(board: chess.Board, candidates: Sequence[str],
                scores: Sequence[float], scorer: Scorer, *,
                knobs: SearchKnobs,
                deadline: float | None = None) -> list[Expansion]:
    """Expand the top-K candidates by root score, respecting the call ceiling
    and (if given) a monotonic-clock deadline. Returns however many finished.

    The deadline is checked *before* starting an expansion, not during one: a
    scoring call is a single batched provider round-trip that already has its
    own timeout, and cancelling one mid-flight would waste the tokens we just
    paid for. So the budget bounds how many expansions we start, and the caller
    ranks whatever came back -- a partial expansion set is still a valid,
    strictly-better-informed ranking of a subset of the candidates."""
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    picked = order[: knobs.candidates]
    budget = _CallBudget(knobs.max_calls)

    def _one(i: int) -> Expansion | None:
        if deadline is not None and time.monotonic() > deadline:
            return None
        if not budget.take(len(candidates)):  # a reply set is ~this big
            return None
        return expand_candidate(board, candidates[i], i, scores[i], scorer,
                                replies=knobs.replies)

    if knobs.concurrency > 1 and len(picked) > 1:
        with ThreadPoolExecutor(max_workers=knobs.concurrency) as pool:
            out = list(pool.map(_one, picked))
    else:
        out = [_one(i) for i in picked]
    return [e for e in out if e is not None]


class _CallBudget:
    """Reserve-before-you-spend ceiling, safe across expansion threads."""

    def __init__(self, limit: int):
        import threading

        self._limit = limit
        self._spent = 0
        self._lock = threading.Lock()

    def take(self, amount: int) -> bool:
        with self._lock:
            if self._limit > 0 and self._spent + amount > self._limit:
                return False
            self._spent += amount
            return True

    @property
    def spent(self) -> int:
        return self._spent


# --------------------------------------------------------------------------- #
# The picker
# --------------------------------------------------------------------------- #
def rank_expansions(expansions: Sequence[Expansion], *, knobs: SearchKnobs,
                    fallback_index: int) -> tuple[int, list[float]]:
    """Minimax over the model's own preference margin: pick the expansion with
    the highest ``V``. Ties (and an empty expansion set) keep the one-ply
    pick, so search only ever *changes* a move on positive evidence."""
    if not expansions:
        return fallback_index, []
    best_root = max(e.root_score for e in expansions)
    values: list[float] = []
    for e in expansions:
        if e.terminal == "checkmate":
            values.append(WIN_VALUE)
            continue
        values.append(candidate_value(
            best_root - e.root_score, e.threat(knobs.variant), knobs.lam
        ))
    top = max(values)
    # Tie-break toward the one-ply pick (highest root score), then by
    # candidate order, so the whole thing stays deterministic.
    winners = [i for i, v in enumerate(values) if v == top]
    pick = max(winners, key=lambda i: (expansions[i].root_score, -expansions[i].index))
    return expansions[pick].index, values


def two_ply_index(board: chess.Board, candidates: Sequence[str],
                  scores: Sequence[float], *, scorer: Scorer,
                  knobs: SearchKnobs | None = None
                  ) -> tuple[int, SearchTelemetry]:
    """Index into ``candidates`` of the move two-ply search wants.

    ``candidates``/``scores`` are the **guard-kept** scored legal moves, so
    search can only ever reorder moves the finishing guards already allowed.
    Any failure -- budget overrun, provider error, a degenerate candidate list
    -- returns the plain one-ply argmax with the reason recorded; the caller
    never has to handle an exception from here.
    """
    k = knobs or search_knobs()
    tel = SearchTelemetry()
    t0 = time.monotonic()
    one_ply = max(range(len(scores)), key=lambda i: scores[i]) if scores else 0
    if len(candidates) < 2:
        tel.reason = "single candidate"
        return one_ply, tel
    deadline = t0 + k.budget_s if k.budget_s > 0 else None
    try:
        expansions = expand_root(board, candidates, scores, scorer,
                                 knobs=k, deadline=deadline)
        tel.expanded = len(expansions)
        tel.calls = sum(e.calls for e in expansions)
        if not expansions:
            tel.reason = "budget exhausted before any expansion"
            return one_ply, tel
        idx, values = rank_expansions(expansions, knobs=k,
                                      fallback_index=one_ply)
        tel.values = values
        tel.searched = True
        tel.reason = "ok" if len(expansions) == min(k.candidates, len(candidates)) \
            else f"partial ({len(expansions)}/{min(k.candidates, len(candidates))})"
        return idx, tel
    except Exception as exc:  # never let search break a game
        tel.reason = f"fallback to one-ply: {type(exc).__name__}: {exc}"
        print(f"[search] {tel.reason}")
        return one_ply, tel
    finally:
        tel.seconds = time.monotonic() - t0


__all__ = [
    "SearchKnobs",
    "SearchTelemetry",
    "Expansion",
    "THREAT_VARIANTS",
    "candidate_value",
    "expand_candidate",
    "expand_root",
    "rank_expansions",
    "search_enabled",
    "search_knobs",
    "search_policy_label",
    "threat_terms",
    "two_ply_index",
]
