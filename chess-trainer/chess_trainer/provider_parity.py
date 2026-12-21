"""
provider_parity -- prove a Fireworks deployment plays like its Tinker twin
==========================================================================

A Fireworks checkpoint is served from a *deployment* of an uploaded model: a
different serving stack from the Tinker sampler the equivalent weights were
trained and evaluated on. Before the live engine is ever pointed at such a
deployment (see :func:`checkpoints.set_default`'s promotion gate) we require
positive, machine-checkable proof that the two stacks *play equivalently*.

This module produces that proof. It runs a versioned, position-disjoint suite
(``data/provider_parity_suite_v1.json``) through both providers and, for every
position:

* renders the **byte-identical** terse prompt (:func:`chess_core.render_prompt`)
  and, for every legal move, the **byte-identical** completion
  (:func:`chess_core.render_completion`);
* teacher-forces each completion's total logprob under *both* providers
  (Tinker ``compute_logprobs`` / Fireworks echo-mode ``score_completions``),
  failing closed on any missing, non-finite, or misaligned score;
* records the raw and mean-centered score vectors, the full move ranking, the
  provider-chosen move, each provider's top margin, the per-position tie-aware
  Spearman rank correlation, centered max/mean/RMSE error, and -- from a local
  single-threaded Stockfish -- the centipawn loss of every legal move plus each
  provider's chosen-move regret and blunder flags.

The aggregate is graded against **pre-registered** thresholds baked into the
suite, plus a fixed-seed one-sided bootstrap upper bound on the increase in
mean chosen-move regret and blunder probability. The verdict is:

* ``equivalent`` -- every threshold passes *and* provenance is complete;
* ``degraded``   -- a substantive ranking/quality failure (real disagreement,
  score drift, regret/blunder increase);
* ``inconclusive`` -- incomplete provenance, a near-tie-only disagreement,
  insufficient sample, or missing/incomplete runtime evidence.

Evidence is written atomically to
``artifacts/provider_parity/<target-id>.json`` and, on a pass, merged onto the
target checkpoint's ``metrics.provider_parity`` with the reference fields the
promotion gate re-reads (it never sets the default).

Nothing here reaches Tinker/Fireworks except the two teacher-forced scoring
calls, so the whole grading pipeline is unit-testable offline with fake
providers (see ``tests/test_provider_parity.py``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone

import chess

from chess_trainer import chess_core

# Bumping this invalidates the meaning of previously-written evidence for the
# gate's freshness accounting -- change it only when the grading math changes.
AUDIT_IMPL_VERSION = "provider-parity-audit/1"

# Suite location (git-tracked, versioned). Resolved relative to this file so it
# is found regardless of the working directory the audit is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SUITE_PATH = os.path.join(_HERE, "data", "provider_parity_suite_v1.json")

# Where evidence lands (one file per target checkpoint id).
EVIDENCE_DIR = os.path.join("chess-trainer", "artifacts", "provider_parity")


# --------------------------------------------------------------------------- #
# Canonicalisation + hashing (must match checkpoints._load_parity_reference)
# --------------------------------------------------------------------------- #
def canonical_json(obj) -> str:
    """The one canonical serialization used for every content hash here.

    ``sort_keys`` + compact separators so the bytes depend only on the content,
    never on key order or incidental whitespace -- identical to the form the
    promotion gate recomputes in ``checkpoints._load_parity_reference`` (mode
    ``canonical``)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj) -> str:
    """SHA256 over :func:`canonical_json` of ``obj`` (UTF-8)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Stdlib tie-aware ranking + Spearman
# --------------------------------------------------------------------------- #
def average_ranks(values: list[float]) -> list[float]:
    """Assign 1-based ranks with ties sharing their average rank.

    ``[3.0, 1.0, 1.0, 2.0]`` -> the two ``1.0`` share ranks 1 and 2 => ``1.5``
    each, ``2.0`` gets rank 3, ``3.0`` gets rank 4. Pure stdlib, deterministic,
    and exactly the convention Spearman's rho with tie-correction expects."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        # positions i..j (0-based) are tied -> ranks (i+1)..(j+1) averaged
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    """Tie-aware Spearman rank correlation of two equal-length vectors.

    Ranks both vectors (average ranks for ties) and returns the Pearson
    correlation of the ranks. Returns ``None`` when it is undefined -- fewer
    than two points, or one vector constant (zero rank variance) -- so callers
    treat "no signal" explicitly rather than dividing by zero. A single legal
    move is a degenerate case handled by the caller (perfect trivial rank)."""
    n = len(a)
    if n != len(b) or n < 2:
        return None
    ra = average_ranks(a)
    rb = average_ranks(b)
    ma = sum(ra) / n
    mb = sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va <= 0.0 or vb <= 0.0:
        return None
    return cov / math.sqrt(va * vb)


def _center(vec: list[float]) -> list[float]:
    """Subtract the mean -- teacher-forced total logprobs differ by a per-prompt
    additive constant between providers (tokenizer BOS handling, normalisation),
    so we compare *centered* vectors: the shape of the preference, not its
    offset."""
    m = sum(vec) / len(vec)
    return [v - m for v in vec]


# --------------------------------------------------------------------------- #
# Provider scoring adapters (the only calls that touch Tinker / Fireworks)
# --------------------------------------------------------------------------- #
class ScoreError(RuntimeError):
    """A provider failed to return a usable score vector for a position.

    Raised (and caught by the runner, which marks the position incomplete and
    the whole audit ``inconclusive``) on missing, non-finite, or misaligned
    scores -- the harness never fabricates a 0.0 that would corrupt a ranking."""


def _validate_scores(scores, n_moves: int, who: str) -> list[float]:
    """Fail closed unless ``scores`` is exactly ``n_moves`` finite floats."""
    if scores is None or len(scores) != n_moves:
        raise ScoreError(
            f"{who}: expected {n_moves} legal-move scores, got "
            f"{None if scores is None else len(scores)} -- misaligned."
        )
    out = []
    for i, s in enumerate(scores):
        if s is None or not math.isfinite(float(s)):
            raise ScoreError(
                f"{who}: score {i} is {s!r} (missing/non-finite) -- cannot rank."
            )
        out.append(float(s))
    return out


def score_tinker(
    sampling_client,
    board: chess.Board,
    moves_uci: list[str],
    tokenizer=None,
    *,
    prompt: str | None = None,
    completions: list[str] | None = None,
) -> list[float]:
    """Teacher-forced total completion logprob for every legal move, on Tinker.

    Byte-identical prompt/completion strings, ``compute_logprobs`` over
    ``prompt_ids + completion_ids``, summing the logprobs of the completion
    span. Mirrors :func:`evaluate.constrained_terse_argmax`'s Tinker branch.
    Raises :class:`ScoreError` on a ``None`` inside a completion span."""
    from tinker import types

    from chess_trainer.tinker_io import await_future, encode

    if tokenizer is None:
        tokenizer = sampling_client.get_tokenizer()
    prompt = prompt if prompt is not None else chess_core.render_prompt(board)
    completions = completions or [
        chess_core.render_completion(chess.Move.from_uci(uci)) for uci in moves_uci
    ]
    if len(completions) != len(moves_uci):
        raise ScoreError("tinker: completion vector is misaligned with legal moves.")
    try:
        prompt_ids = encode(tokenizer, prompt)
        futures, spans = [], []
        # Dispatch every legal completion before awaiting any result. Tinker's
        # futures pipeline the remote work; resolving inside this loop would
        # serialize a deterministic audit into hundreds of round trips.
        for completion in completions:
            completion_ids = encode(tokenizer, completion)
            futures.append(
                sampling_client.compute_logprobs(
                    types.ModelInput.from_ints(prompt_ids + completion_ids)
                )
            )
            spans.append(len(prompt_ids))
        scores: list[float] = []
        for fut, start in zip(futures, spans):
            lps = await_future(fut, "compute_logprobs(parity scoring)")[start:]
            if not lps or any(lp is None for lp in lps):
                raise ScoreError(
                    "Tinker compute_logprobs returned an empty or None-containing "
                    "completion span -- cannot rank legal moves."
                )
            scores.append(sum(lps))
    except ScoreError:
        raise
    except Exception as exc:  # noqa: BLE001 -- provider failure is evidence
        raise ScoreError(f"Tinker teacher-forced scoring failed: {exc}") from exc
    return _validate_scores(scores, len(moves_uci), "tinker")


def score_fireworks(
    sampling_client,
    board: chess.Board,
    moves_uci: list[str],
    *,
    prompt: str | None = None,
    completions: list[str] | None = None,
    max_workers: int | None = None,
) -> list[float]:
    """Teacher-forced total completion logprob for every legal move, on Fireworks.

    Same byte-identical strings, scored by the echo-mode
    :func:`fireworks_io.score_completions` (which itself raises on an empty or
    None span). Wraps any failure as :class:`ScoreError`."""
    from chess_trainer.fireworks_io import score_completions

    prompt = prompt if prompt is not None else chess_core.render_prompt(board)
    completions = completions or [
        chess_core.render_completion(chess.Move.from_uci(u)) for u in moves_uci
    ]
    if len(completions) != len(moves_uci):
        raise ScoreError("fireworks: completion vector is misaligned with legal moves.")
    try:
        scores = score_completions(
            prompt,
            completions,
            sampling_client=sampling_client,
            max_workers=max_workers,
        )
    except Exception as exc:  # noqa: BLE001 -- normalise to fail-closed ScoreError
        raise ScoreError(f"Fireworks echo scoring failed: {exc}") from exc
    return _validate_scores(scores, len(moves_uci), "fireworks")


# --------------------------------------------------------------------------- #
# Stockfish cp-loss adapter (real, local, deterministic at fixed depth)
# --------------------------------------------------------------------------- #
def cp_loss_vector(engine, board: chess.Board, moves_uci: list[str], depth: int) -> list[int]:
    """Centipawn loss of every legal move vs best play, mover's view.

    One :func:`stockfish_engine.evaluate_cp` of the position (best available)
    then, per move, ``best - (-eval after push)`` floored at 0 -- the same
    convention as :func:`stockfish_engine.move_cp_loss` and the RL reward. A
    single position eval is shared across all moves to keep it cheap."""
    from chess_trainer import stockfish_engine as sf

    positions = [board.copy(stack=False)]
    for uci in moves_uci:
        after = board.copy(stack=False)
        after.push(chess.Move.from_uci(uci))
        positions.append(after)
    if hasattr(engine, "evaluate_many"):
        evaluations = engine.evaluate_many(positions, depth)
    else:
        evaluations = [sf.evaluate_cp(engine, pos, depth=depth) for pos in positions]
    best = evaluations[0]
    losses: list[int] = []
    for after_eval in evaluations[1:]:
        played = -after_eval
        losses.append(max(0, best - played))
    return losses


# --------------------------------------------------------------------------- #
# Suite loading + validation
# --------------------------------------------------------------------------- #
REQUIRED_STRATA = [
    "opening", "middlegame", "endgame", "tactical",
    "quiet", "winning", "losing", "near_tied",
]


class SuiteError(RuntimeError):
    """The parity suite is malformed, mis-hashed, or fails a coverage rule."""


def load_suite(path: str = DEFAULT_SUITE_PATH) -> dict:
    """Load, hash-verify, and structurally validate the parity suite.

    Recomputes the canonical SHA256 over the suite *minus* its declared
    ``suite_hash`` and requires a match; then checks: a version, every position
    replays from the start position to its declared FEN by its ``moves_uci``
    (byte-identical FEN), no position is terminal (must have >=1 legal move),
    position keys (``fen``) are unique, ``position_disjoint`` is declared true,
    every required stratum is covered, and the pre-registered thresholds are
    present. Raises :class:`SuiteError` on the first problem."""
    if not os.path.exists(path):
        raise SuiteError(f"parity suite not found at {path!r}.")
    with open(path, "rb") as f:
        raw = f.read()
    try:
        suite = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise SuiteError(f"parity suite at {path!r} is not valid JSON: {exc}") from exc
    if not isinstance(suite, dict):
        raise SuiteError("parity suite must be a JSON object.")

    declared = suite.get("suite_hash")
    if not declared:
        raise SuiteError("parity suite is missing suite_hash.")
    body = {k: v for k, v in suite.items() if k != "suite_hash"}
    recomputed = canonical_sha256(body)
    if recomputed != declared:
        raise SuiteError(
            f"parity suite hash mismatch (declared {declared!r}, recomputed "
            f"{recomputed!r}) -- suite tampered or hash stale."
        )

    if not suite.get("version"):
        raise SuiteError("parity suite is missing a version.")
    if suite.get("position_disjoint") is not True:
        raise SuiteError("parity suite must declare position_disjoint: true.")
    thresholds = suite.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        raise SuiteError("parity suite is missing pre-registered thresholds.")

    positions = suite.get("positions")
    if not isinstance(positions, list) or not positions:
        raise SuiteError("parity suite has no positions.")

    seen_keys: set[str] = set()
    seen_ids: set[str] = set()
    strata_seen: set[str] = set()
    key_field = suite.get("position_key_field", "fen")
    for p in positions:
        pid = p.get("id")
        if not pid or pid in seen_ids:
            raise SuiteError(f"parity suite position id missing or duplicated: {pid!r}.")
        seen_ids.add(pid)
        board = chess.Board()
        try:
            for u in p.get("moves_uci") or []:
                mv = chess.Move.from_uci(u)
                if mv not in board.legal_moves:
                    raise SuiteError(f"position {pid}: illegal move {u!r} in history.")
                board.push(mv)
        except (ValueError, SuiteError) as exc:
            if isinstance(exc, SuiteError):
                raise
            raise SuiteError(f"position {pid}: bad move history ({exc}).") from exc
        if board.fen() != p.get("fen"):
            raise SuiteError(
                f"position {pid}: replayed FEN {board.fen()!r} != declared {p.get('fen')!r}."
            )
        if not list(board.legal_moves):
            raise SuiteError(f"position {pid}: terminal (no legal moves) -- cannot rank.")
        key = p.get(key_field)
        if not key or key in seen_keys:
            raise SuiteError(f"position {pid}: missing or duplicate position key {key!r}.")
        seen_keys.add(key)
        strata_seen.update(p.get("strata") or [])
        if not p.get("primary_stratum"):
            raise SuiteError(f"position {pid}: missing primary_stratum.")

    missing = [s for s in REQUIRED_STRATA if s not in strata_seen]
    if missing:
        raise SuiteError(f"parity suite missing coverage for strata: {missing}.")

    return suite


def render_position_inputs(pos: dict) -> tuple[chess.Board, list[str], str, list[str]]:
    """Replay one frozen suite position and render its single shared score input.

    Both providers receive these exact Python strings. Replaying ``moves_uci``
    (rather than loading only the FEN) preserves the move history embedded in
    the production prompt; the FEN equality check catches any suite drift.
    """
    board = chess_core.board_from_uci_moves(pos["moves_uci"])
    if board.fen() != pos["fen"]:
        raise SuiteError(
            f"suite replay drift for {pos['id']}: {board.fen()} != {pos['fen']}"
        )
    moves = chess_core.legal_moves_sorted(board)
    prompt = chess_core.render_prompt(board)
    completions = [
        chess_core.render_completion(chess.Move.from_uci(u)) for u in moves
    ]
    return board, moves, prompt, completions


# --------------------------------------------------------------------------- #
# Per-position grading
# --------------------------------------------------------------------------- #
@dataclass
class PositionResult:
    """Everything the audit records for one position (JSON-serialisable via
    :meth:`to_dict`). ``complete_legal_scores`` gates the whole audit: any
    position that could not be fully, finitely scored on both providers forces
    an ``inconclusive`` verdict."""

    id: str
    fen: str
    primary_stratum: str
    strata: list[str]
    moves_uci: list[str]
    rendered_prompt: str | None = None
    rendered_completions: list[str] = field(default_factory=list)
    complete_legal_scores: bool = False
    error: str | None = None
    source_scores: list[float] = field(default_factory=list)
    target_scores: list[float] = field(default_factory=list)
    source_centered: list[float] = field(default_factory=list)
    target_centered: list[float] = field(default_factory=list)
    source_ranking: list[str] = field(default_factory=list)
    target_ranking: list[str] = field(default_factory=list)
    source_choice: str | None = None
    target_choice: str | None = None
    source_top_margin: float | None = None
    target_top_margin: float | None = None
    top_agree: bool | None = None
    source_near_tie: bool | None = None
    spearman: float | None = None
    centered_max_abs_error: float | None = None
    centered_mean_abs_error: float | None = None
    centered_rmse: float | None = None
    cp_loss: list[int] = field(default_factory=list)
    source_regret_cp: int | None = None
    target_regret_cp: int | None = None
    source_blunder: bool | None = None
    target_blunder: bool | None = None
    source_severe: bool | None = None
    target_severe: bool | None = None

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        return d


def _ranking(moves_uci: list[str], scores: list[float]) -> list[str]:
    """Moves best (highest score) first; UCI-ascending tie-break for
    determinism (matches :func:`chess_core.legal_moves_sorted` ordering)."""
    return [m for m, _ in sorted(zip(moves_uci, scores), key=lambda t: (-t[1], t[0]))]


def _top_margin(scores: list[float]) -> float:
    """Gap between the best and second-best score (0.0 if a single move)."""
    if len(scores) < 2:
        return 0.0
    s = sorted(scores, reverse=True)
    return s[0] - s[1]


def grade_position(
    pos: dict,
    source_scores: list[float],
    target_scores: list[float],
    cp_loss: list[int],
    thresholds: dict,
) -> PositionResult:
    """Turn two validated score vectors + a cp-loss vector into a full record.

    Pure and deterministic: no I/O, no provider calls. Records raw/centered
    vectors, both rankings and chosen moves, both top margins, the tie-aware
    Spearman of the centered vectors, centered max/mean/RMSE error, and the
    Stockfish regret + blunder/severe flags for each provider's choice. The
    source near-tie band (top margin <= threshold) is what later distinguishes
    a *substantive* top-move disagreement from an excusable near-tie one."""
    moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
    n = len(moves)
    res = PositionResult(
        id=pos["id"], fen=pos["fen"], primary_stratum=pos["primary_stratum"],
        strata=list(pos.get("strata") or []), moves_uci=moves,
    )
    src = _validate_scores(source_scores, n, "source")
    tgt = _validate_scores(target_scores, n, "target")
    if len(cp_loss) != n:
        raise ScoreError(f"cp_loss length {len(cp_loss)} != {n} legal moves.")

    res.source_scores = src
    res.target_scores = tgt
    sc = _center(src)
    tc = _center(tgt)
    res.source_centered = sc
    res.target_centered = tc
    res.source_ranking = _ranking(moves, src)
    res.target_ranking = _ranking(moves, tgt)
    res.source_choice = res.source_ranking[0]
    res.target_choice = res.target_ranking[0]
    res.source_top_margin = _top_margin(src)
    res.target_top_margin = _top_margin(tgt)
    res.top_agree = res.source_choice == res.target_choice
    band = float(thresholds["source_near_tie_margin_logprob"])
    res.source_near_tie = res.source_top_margin <= band

    # Rank correlation on the centered vectors (centering is order-preserving,
    # so this equals the raw-score correlation; centered is the audited form).
    if n < 2:
        res.spearman = 1.0  # a single legal move: trivially perfectly ranked.
    else:
        res.spearman = spearman(sc, tc)

    diffs = [a - b for a, b in zip(sc, tc)]
    absd = [abs(d) for d in diffs]
    res.centered_max_abs_error = max(absd)
    res.centered_mean_abs_error = sum(absd) / n
    res.centered_rmse = math.sqrt(sum(d * d for d in diffs) / n)

    res.cp_loss = [int(x) for x in cp_loss]
    loss_by_move = dict(zip(moves, res.cp_loss))
    res.source_regret_cp = loss_by_move[res.source_choice]
    res.target_regret_cp = loss_by_move[res.target_choice]
    blunder = int(thresholds["blunder_cp_loss"])
    severe = int(thresholds["severe_blunder_cp_loss"])
    res.source_blunder = res.source_regret_cp >= blunder
    res.target_blunder = res.target_regret_cp >= blunder
    res.source_severe = res.source_regret_cp >= severe
    res.target_severe = res.target_regret_cp >= severe

    res.complete_legal_scores = True
    return res


# --------------------------------------------------------------------------- #
# Deterministic one-sided bootstrap
# --------------------------------------------------------------------------- #
def bootstrap_upper_bound(
    deltas: list[float], iterations: int, confidence: float, seed: int
) -> float:
    """One-sided upper confidence bound on the mean of ``deltas``.

    Fixed-seed paired bootstrap: resample the per-position paired deltas
    (target-minus-source regret, or target-minus-source blunder indicator) with
    replacement ``iterations`` times, take each resample's mean, and return the
    ``confidence`` quantile -- the one-sided upper bound we compare to the
    pre-registered ceiling. Seeded ``random.Random`` so the number is
    byte-reproducible for a given (deltas, iterations, confidence, seed)."""
    if not deltas:
        return 0.0
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(iterations):
        s = 0.0
        for _ in range(n):
            s += deltas[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    idx = min(n_ := len(means) - 1, max(0, int(math.ceil(confidence * n_))))
    return means[idx]


# --------------------------------------------------------------------------- #
# Aggregation + verdict
# --------------------------------------------------------------------------- #
def aggregate(results: list[PositionResult], thresholds: dict) -> dict:
    """Roll per-position records into the audited aggregate metrics.

    Only complete positions contribute. Computes top-move agreement overall and
    *outside the source near-tie band* (the substantive lane), mean Spearman,
    the worst centered max-abs error and pooled centered RMSE, the explicit
    near-tie disagreements vs substantive disagreements, and the fixed-seed
    bootstrap upper bounds on the mean regret increase and blunder-probability
    increase (target minus source)."""
    complete = [r for r in results if r.complete_legal_scores]
    n = len(complete)
    agg: dict = {"n_positions": len(results), "n_complete": n}
    if n == 0:
        return agg

    agree = [r for r in complete if r.top_agree]
    agg["top_move_agreement"] = len(agree) / n

    outside = [r for r in complete if not r.source_near_tie]
    outside_agree = [r for r in outside if r.top_agree]
    agg["n_outside_near_tie"] = len(outside)
    agg["agreement_outside_near_tie"] = (
        len(outside_agree) / len(outside) if outside else 1.0
    )

    near_tie_disagreements = [
        r.id for r in complete if not r.top_agree and r.source_near_tie
    ]
    substantive_disagreements = [
        r.id for r in complete if not r.top_agree and not r.source_near_tie
    ]
    agg["near_tie_disagreements"] = near_tie_disagreements
    agg["substantive_disagreements"] = substantive_disagreements

    spearmans = [r.spearman for r in complete if r.spearman is not None]
    agg["mean_spearman"] = sum(spearmans) / len(spearmans) if spearmans else None
    agg["n_spearman"] = len(spearmans)

    agg["centered_max_abs_error"] = max(r.centered_max_abs_error for r in complete)
    # Pooled RMSE across every legal-move error, not a mean of per-position RMSEs.
    total_sq = 0.0
    total_ct = 0
    for r in complete:
        for a, b in zip(r.source_centered, r.target_centered):
            total_sq += (a - b) ** 2
            total_ct += 1
    agg["centered_rmse"] = math.sqrt(total_sq / total_ct) if total_ct else 0.0

    regret_deltas = [
        float(r.target_regret_cp - r.source_regret_cp) for r in complete
    ]
    blunder_deltas = [
        float(int(r.target_blunder) - int(r.source_blunder)) for r in complete
    ]
    agg["mean_source_regret_cp"] = sum(r.source_regret_cp for r in complete) / n
    agg["mean_target_regret_cp"] = sum(r.target_regret_cp for r in complete) / n
    agg["mean_regret_delta_cp"] = sum(regret_deltas) / n
    agg["source_blunder_prob"] = sum(int(r.source_blunder) for r in complete) / n
    agg["target_blunder_prob"] = sum(int(r.target_blunder) for r in complete) / n
    agg["blunder_prob_delta"] = sum(blunder_deltas) / n

    iters = int(thresholds["bootstrap_iterations"])
    conf = float(thresholds["bootstrap_confidence"])
    seed = int(thresholds["bootstrap_seed"])
    agg["regret_increase_bootstrap_upper"] = bootstrap_upper_bound(
        regret_deltas, iters, conf, seed
    )
    agg["blunder_prob_increase_bootstrap_upper"] = bootstrap_upper_bound(
        blunder_deltas, iters, conf, seed
    )
    return agg


# Minimum complete positions below which the sample is too small to conclude.
MIN_SAMPLE = 8


def decide(
    aggregate_metrics: dict,
    thresholds: dict,
    provenance_complete: bool,
    legal_scores_complete: bool = True,
) -> dict:
    """Grade the aggregate against the pre-registered thresholds -> verdict.

    Returns ``{"checks": {...bool}, "passed": bool, "verdict": str,
    "reasons": [...]}``. A ``check`` is ``True`` when its threshold holds.

    Verdict logic (fail-closed):
      * ``inconclusive`` if provenance is incomplete, the sample is too small,
        or evidence is missing -- we cannot conclude either way;
      * ``inconclusive`` if the *only* failure is a near-tie disagreement
        (no substantive lane failure) -- a coin-flip between near-equal moves
        is not proof of divergence;
      * ``degraded`` for any substantive ranking/quality failure (real
        disagreement, score drift, rank-correlation, regret/blunder increase);
      * ``equivalent`` only when every check passes *and* provenance complete.
    """
    a = aggregate_metrics
    checks: dict = {}
    reasons: list[str] = []

    n = a.get("n_complete", 0)
    checks["sufficient_sample"] = n >= MIN_SAMPLE
    checks["provenance_complete"] = bool(provenance_complete)
    checks["legal_scores_complete"] = bool(legal_scores_complete)

    def _chk(name, ok, why):
        checks[name] = bool(ok)
        if not ok:
            reasons.append(why)

    if n >= MIN_SAMPLE:
        _chk(
            "top_move_agreement",
            a.get("top_move_agreement", 0.0) >= thresholds["top_move_agreement_min"],
            f"top-move agreement {a.get('top_move_agreement')} < "
            f"{thresholds['top_move_agreement_min']}",
        )
        _chk(
            "agreement_outside_near_tie",
            a.get("agreement_outside_near_tie", 0.0)
            >= thresholds["agreement_outside_near_tie_min"],
            f"agreement outside source near-tie band "
            f"{a.get('agreement_outside_near_tie')} < "
            f"{thresholds['agreement_outside_near_tie_min']}",
        )
        _chk(
            "no_substantive_disagreements",
            not a.get("substantive_disagreements"),
            f"substantive disagreements: {a.get('substantive_disagreements')}",
        )
        _chk(
            "mean_spearman",
            a.get("mean_spearman") is not None
            and a["mean_spearman"] >= thresholds["mean_spearman_min"],
            f"mean Spearman {a.get('mean_spearman')} < {thresholds['mean_spearman_min']}",
        )
        _chk(
            "centered_max_abs_error",
            a.get("centered_max_abs_error", math.inf)
            <= thresholds["centered_max_abs_error_max"],
            f"centered max abs error {a.get('centered_max_abs_error')} > "
            f"{thresholds['centered_max_abs_error_max']}",
        )
        _chk(
            "centered_rmse",
            a.get("centered_rmse", math.inf) <= thresholds["centered_rmse_max"],
            f"centered RMSE {a.get('centered_rmse')} > {thresholds['centered_rmse_max']}",
        )
        _chk(
            "regret_increase_bounded",
            a.get("regret_increase_bootstrap_upper", math.inf)
            <= thresholds["regret_increase_cp_bootstrap_upper_max"],
            f"regret-increase bootstrap upper {a.get('regret_increase_bootstrap_upper')} "
            f"> {thresholds['regret_increase_cp_bootstrap_upper_max']}cp",
        )
        _chk(
            "blunder_prob_increase_bounded",
            a.get("blunder_prob_increase_bootstrap_upper", math.inf)
            <= thresholds["blunder_prob_increase_bootstrap_upper_max"],
            f"blunder-prob-increase bootstrap upper "
            f"{a.get('blunder_prob_increase_bootstrap_upper')} > "
            f"{thresholds['blunder_prob_increase_bootstrap_upper_max']}",
        )

    passed = bool(checks) and all(checks.values())

    # Which failures are *substantive* (=> degraded) vs merely near-tie/soft
    # (=> inconclusive)? Anything other than a near-tie-only disagreement is
    # substantive quality/ranking evidence.
    substantive_failed = [
        name
        for name in (
            "agreement_outside_near_tie",
            "no_substantive_disagreements",
            "mean_spearman",
            "centered_max_abs_error",
            "centered_rmse",
            "regret_increase_bounded",
            "blunder_prob_increase_bounded",
        )
        if name in checks and not checks[name]
    ]

    if passed and provenance_complete and legal_scores_complete:
        verdict = "equivalent"
    elif not legal_scores_complete or n < MIN_SAMPLE:
        verdict = "inconclusive"
        if not legal_scores_complete:
            reasons.append("legal-move score evidence incomplete")
        if n < MIN_SAMPLE:
            reasons.append(f"insufficient sample ({n} < {MIN_SAMPLE})")
    elif substantive_failed:
        # Missing historical export hashes prevent an equivalence conclusion,
        # but they must not mask direct substantive ranking/quality drift found
        # between the exact live source sampler and target deployment.
        verdict = "degraded"
    elif not provenance_complete:
        verdict = "inconclusive"
        reasons.append("provenance incomplete")
    else:
        # The only failing check is the overall top-move agreement driven purely
        # by near-tie disagreements: cannot prove divergence -> inconclusive.
        verdict = "inconclusive"
        reasons.append("only near-tie top-move disagreements failed")

    return {
        "checks": checks,
        "passed": passed,
        "verdict": verdict,
        "reasons": reasons,
        "substantive_failed": substantive_failed,
    }


# --------------------------------------------------------------------------- #
# Evidence assembly + atomic write + gate binding
# --------------------------------------------------------------------------- #
def build_evidence(
    *,
    source_entry: dict,
    target_entry: dict,
    suite: dict,
    suite_path: str,
    provenance: dict,
    results: list[PositionResult],
    aggregate_metrics: dict,
    decision: dict,
    created_at: str,
    depth: int,
) -> dict:
    """Assemble the full evidence document (before its own hash is stamped in).

    Carries exactly what the promotion gate re-reads and cross-checks: source
    id/path, target id/path (with the Fireworks deployment suffix), the
    provenance manifest path/hash and its input-manifest completeness flag, the
    suite path/version/hash, a ``status`` of ``complete``, every position with
    its ``complete_legal_scores`` flag, the thresholds and their pass/fail
    checks, the boolean ``passed``, the verdict, the creation timestamp, and
    the audit implementation version. The canonical evidence hash is added by
    :func:`_finalize_evidence`."""
    all_complete = all(r.complete_legal_scores for r in results)
    provenance_complete = bool(
        decision["checks"].get("provenance_complete")
    )
    evidence = {
        "schema": "provider-parity-evidence/1",
        "audit_impl_version": AUDIT_IMPL_VERSION,
        "created_at": created_at,
        "status": "complete",
        "source": {
            "checkpoint_id": source_entry.get("id"),
            "sampler_path": source_entry.get("sampler_path"),
        },
        "target": {
            "checkpoint_id": target_entry.get("id"),
            "sampler_path": target_entry.get("sampler_path"),
            # Explicit deployment surface: the '#deployment' suffix the gate
            # requires to prove the *serving* stack (not a bare model id).
            "deployment": (target_entry.get("sampler_path") or "").split("#", 1)[-1]
            if "#" in (target_entry.get("sampler_path") or "")
            else None,
        },
        "provenance": {
            "path": provenance.get("path"),
            "sha256": provenance.get("sha256"),
            "hash_mode": provenance.get("hash_mode", "canonical"),
            "input_manifest_complete": bool(provenance.get("input_manifest_complete")),
        },
        "suite": {
            "path": suite_path,
            "version": suite.get("version"),
            "hash": suite.get("suite_hash"),
        },
        "stockfish_depth": depth,
        "legal_scores_complete": all_complete,
        "all_positions_complete": all_complete,
        "provenance_complete": provenance_complete,
        "thresholds": suite.get("thresholds"),
        "checks": decision["checks"],
        "passed": decision["passed"],
        "verdict": decision["verdict"],
        "reasons": decision["reasons"],
        "aggregate": aggregate_metrics,
        "positions": [r.to_dict() for r in results],
    }
    return evidence


def _finalize_evidence(evidence: dict) -> dict:
    """Stamp the canonical evidence hash over everything but the hash itself."""
    body = {k: v for k, v in evidence.items() if k != "evidence_hash"}
    evidence = dict(body)
    evidence["evidence_hash"] = canonical_sha256(body)
    return evidence


def write_evidence(evidence: dict, target_id: str, out_path: str | None = None) -> str:
    """Atomically write finalized evidence to ``<out>/<target-id>.json``.

    Uses ``pointer_file.write_json_atomic`` (temp file + rename) so a crashed
    write never leaves a half-written evidence file the gate might read."""
    from chess_trainer.pointer_file import write_json_atomic

    path = out_path or os.path.join(EVIDENCE_DIR, f"{target_id}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_json_atomic(path, evidence)
    return path


def progress_path(target_id: str, out_path: str | None = None) -> str:
    """Sidecar used only while the expensive deterministic audit is running."""
    final = out_path or os.path.join(EVIDENCE_DIR, f"{target_id}.json")
    root, ext = os.path.splitext(final)
    return f"{root}.progress{ext or '.json'}"


def progress_binding(
    *,
    source_entry: dict,
    target_entry: dict,
    suite: dict,
    provenance: dict,
    depth: int,
) -> dict:
    """Identity of all inputs whose scores may be resumed together."""
    return {
        "audit_impl_version": AUDIT_IMPL_VERSION,
        "source_checkpoint_id": source_entry.get("id"),
        "source_sampler_path": source_entry.get("sampler_path"),
        "target_checkpoint_id": target_entry.get("id"),
        "target_sampler_path": target_entry.get("sampler_path"),
        "suite_version": suite.get("version"),
        "suite_hash": suite.get("suite_hash"),
        "provenance_path": provenance.get("path"),
        "provenance_sha256": provenance.get("sha256"),
        "stockfish_depth": int(depth),
    }


def write_progress(
    path: str,
    *,
    binding: dict,
    created_at: str,
    results: list[PositionResult],
) -> None:
    """Atomically checkpoint completed positions with a canonical self-hash."""
    from chess_trainer.pointer_file import write_json_atomic

    body = {
        "schema": "provider-parity-progress/1",
        "binding": binding,
        "created_at": created_at,
        "positions": [r.to_dict() for r in results],
    }
    body["progress_hash"] = canonical_sha256(body)
    write_json_atomic(path, body)


def load_progress(
    path: str,
    *,
    binding: dict,
    suite: dict,
) -> tuple[str | None, dict[str, PositionResult]]:
    """Load only exact-input, self-consistent progress; stale data fails closed."""
    if not os.path.exists(path):
        return None, {}
    with open(path, "r", encoding="utf-8") as f:
        body = json.load(f)
    claimed = body.get("progress_hash")
    unhashed = {k: v for k, v in body.items() if k != "progress_hash"}
    if claimed != canonical_sha256(unhashed):
        raise RuntimeError(f"provider parity progress hash mismatch: {path}")
    if body.get("schema") != "provider-parity-progress/1":
        raise RuntimeError(f"unsupported provider parity progress schema: {path}")
    if body.get("binding") != binding:
        raise RuntimeError(
            "stale provider parity progress does not match the exact source, "
            "deployment, suite, provenance, implementation, and Stockfish depth."
        )

    expected = {p["id"]: p for p in suite["positions"]}
    loaded: dict[str, PositionResult] = {}
    for raw in body.get("positions") or []:
        result = PositionResult(**raw)
        pos = expected.get(result.id)
        if pos is None or result.id in loaded:
            raise RuntimeError(f"invalid/duplicate position in parity progress: {result.id}")
        board, moves, prompt, completions = render_position_inputs(pos)
        del board
        if (
            result.fen != pos["fen"]
            or result.moves_uci != moves
            or result.rendered_prompt != prompt
            or result.rendered_completions != completions
        ):
            raise RuntimeError(f"rendered input drift in parity progress: {result.id}")
        if result.complete_legal_scores and (
            len(result.source_scores) != len(moves)
            or len(result.target_scores) != len(moves)
            or len(result.cp_loss) != len(moves)
        ):
            raise RuntimeError(f"incomplete score vector in parity progress: {result.id}")
        loaded[result.id] = result
    return body.get("created_at"), loaded


def parity_metrics_record(
    *,
    evidence: dict,
    evidence_path: str,
    provenance: dict,
    suite: dict,
) -> dict:
    """The ``metrics.provider_parity`` record the promotion gate re-reads.

    Mirrors exactly the fields :func:`checkpoints._check_fireworks_promotion_gate`
    and :func:`checkpoints._load_parity_reference` require: source/target id +
    sampler path bindings, suite version/hash, and the two hash-verified
    references (``report`` = this evidence file, ``manifest`` = the provenance
    file), plus the verdict/passed booleans. Both references are ``canonical``
    hash-mode so the gate recomputes over the same canonical JSON this module
    hashed."""
    return {
        "source_checkpoint_id": evidence["source"]["checkpoint_id"],
        "source_sampler_path": evidence["source"]["sampler_path"],
        "target_checkpoint_id": evidence["target"]["checkpoint_id"],
        "target_sampler_path": evidence["target"]["sampler_path"],
        "suite_version": suite.get("version"),
        "suite_hash": suite.get("suite_hash"),
        "verdict": evidence["verdict"],
        "passed": evidence["passed"],
        "audit_impl_version": evidence["audit_impl_version"],
        "created_at": evidence["created_at"],
        "evidence_hash": evidence["evidence_hash"],
        "report": {
            "path": evidence_path,
            # Gate hashes the complete parsed report.  ``evidence_hash`` is a
            # self-check over the body without its own hash field; the artifact
            # reference must instead hash the full JSON object.
            "sha256": canonical_sha256(evidence),
            "hash_mode": "canonical",
        },
        "manifest": {
            "path": provenance.get("path"),
            "sha256": provenance.get("sha256"),
            "hash_mode": provenance.get("hash_mode", "canonical"),
        },
    }


def annotate_target_metrics(target_entry: dict, parity_record: dict) -> dict:
    """Merge ``provider_parity`` onto a *copy* of the target's metrics.

    Returns a new metrics dict (never mutates the input, never touches the
    registry default). The caller registers/updates the checkpoint; this only
    prepares the merged metrics so the promotion gate has evidence to read."""
    metrics = dict(target_entry.get("metrics") or {})
    metrics["provider_parity"] = parity_record
    return metrics


def annotate_source_metrics(
    source_entry: dict, parity_record: dict
) -> dict:
    """Reference a target audit from its exact Tinker source entry."""
    metrics = dict(source_entry.get("metrics") or {})
    audits = dict(metrics.get("provider_copy_audits") or {})
    audits[parity_record["target_checkpoint_id"]] = {
        "target_checkpoint_id": parity_record["target_checkpoint_id"],
        "target_sampler_path": parity_record["target_sampler_path"],
        "suite_version": parity_record["suite_version"],
        "suite_hash": parity_record["suite_hash"],
        "verdict": parity_record["verdict"],
        "passed": parity_record["passed"],
        "created_at": parity_record["created_at"],
        "report": dict(parity_record["report"]),
        "manifest": dict(parity_record["manifest"]),
    }
    metrics["provider_copy_audits"] = audits
    return metrics


# --------------------------------------------------------------------------- #
# Live runner (not exercised by offline tests; guarded by explicit CLI use)
# --------------------------------------------------------------------------- #
def _load_provenance(manifest_path: str) -> dict:
    """Load a provenance manifest and describe it for the evidence binding.

    Returns ``{path, sha256 (canonical over the manifest body), hash_mode,
    input_manifest_complete, body}``. ``input_manifest_complete`` reflects the
    manifest's own declaration (a run that could not fully capture its inputs
    marks itself incomplete, forcing an inconclusive verdict)."""
    with open(manifest_path, "rb") as f:
        raw = f.read()
    body = json.loads(raw.decode("utf-8"))
    return {
        "path": manifest_path,
        "sha256": canonical_sha256(body),
        "hash_mode": "canonical",
        "input_manifest_complete": bool(body.get("input_manifest_complete")),
        "body": body,
    }


def _validate_provenance_binding(
    body: dict, source_entry: dict, target_entry: dict
) -> None:
    """Bind export provenance to this exact sampler, model, and deployment."""
    source_path = source_entry.get("sampler_path")
    target_path = target_entry.get("sampler_path") or ""
    model_pointer = target_path.removeprefix("fireworks://")
    if "#" not in model_pointer:
        raise RuntimeError("target Fireworks path has no deployment suffix.")
    model, deployment = model_pointer.split("#", 1)
    recorded_source = (body.get("source") or {}).get("tinker_sampler_checkpoint")
    fireworks = body.get("fireworks") or {}
    if recorded_source != source_path:
        raise RuntimeError(
            "provenance source sampler does not match the registry source path."
        )
    if fireworks.get("model") != model:
        raise RuntimeError(
            "provenance Fireworks model does not match the target pointer."
        )
    if fireworks.get("deployment") != deployment:
        raise RuntimeError(
            "provenance deployment does not match the target pointer."
        )
    if body.get("pointer") != target_path:
        raise RuntimeError(
            "provenance pointer does not match the target registry path."
        )


def _audit_position(
    *,
    pos: dict,
    source_client,
    source_tokenizer,
    target_client,
    stockfish_pool,
    thresholds: dict,
    depth: int,
    fireworks_workers: int,
) -> PositionResult:
    """Score and grade one frozen position; provider failures stay explicit."""
    board, moves, prompt, completions = render_position_inputs(pos)
    try:
        src_scores = score_tinker(
            source_client,
            board,
            moves,
            tokenizer=source_tokenizer,
            prompt=prompt,
            completions=completions,
        )
        tgt_scores = score_fireworks(
            target_client,
            board,
            moves,
            prompt=prompt,
            completions=completions,
            max_workers=fireworks_workers,
        )
        losses = cp_loss_vector(stockfish_pool, board, moves, depth)
        result = grade_position(pos, src_scores, tgt_scores, losses, thresholds)
        result.rendered_prompt = prompt
        result.rendered_completions = completions
        return result
    except ScoreError as exc:
        return PositionResult(
            id=pos["id"],
            fen=pos["fen"],
            primary_stratum=pos["primary_stratum"],
            strata=list(pos.get("strata") or []),
            moves_uci=moves,
            rendered_prompt=prompt,
            rendered_completions=completions,
            complete_legal_scores=False,
            error=str(exc),
        )


def run_audit(
    *,
    source_id: str,
    target_id: str,
    provenance_manifest: str,
    suite_path: str = DEFAULT_SUITE_PATH,
    out_path: str | None = None,
    depth: int | None = None,
    workers: int | None = None,
    created_at: str | None = None,
) -> dict:
    """End-to-end live audit: score both providers, grade, write evidence.

    Loads the *exact* registry entries for ``source_id`` / ``target_id`` (a
    Tinker sampler and a Fireworks deployment), verifies the suite, teacher-
    forces every legal move on both providers per position, grades against the
    pre-registered thresholds, writes atomic evidence, and returns it. Any
    position that fails to score fully is marked incomplete (fail-closed ->
    inconclusive). This is the only function that touches the providers; the
    offline tests exercise every pure helper it composes."""
    from chess_trainer import checkpoints
    from chess_trainer import stockfish_engine as sf
    from chess_trainer.config import CONFIG
    from chess_trainer.fireworks_io import FireworksSamplingClient, resolve_model_for_path
    from chess_trainer.provider_io import make_service_client
    from chess_trainer.run_status import RunStatus

    depth = depth or CONFIG.teacher_depth
    # Audit positions run concurrently. Fireworks per-position concurrency is
    # divided from a global ~32-request budget; Stockfish uses one deterministic
    # single-threaded process per worker.
    workers = workers or 4
    status = RunStatus(f"provider-parity-{target_id}", kind="provider_parity",
                       total_steps=len(load_suite(suite_path)["positions"]),
                       phase="loading", workers=workers, depth=depth,
                       suite_path=suite_path)

    try:
        source_entry = checkpoints.get_checkpoint(source_id)
        target_entry = checkpoints.get_checkpoint(target_id)
        if source_entry is None:
            raise RuntimeError(f"source checkpoint {source_id!r} not in registry.")
        if target_entry is None:
            raise RuntimeError(f"target checkpoint {target_id!r} not in registry.")

        suite = load_suite(suite_path)
        provenance = _load_provenance(provenance_manifest)
        _validate_provenance_binding(
            provenance["body"], source_entry, target_entry
        )
        provenance_complete = provenance["input_manifest_complete"]

        # Exact provider clients from the exact registry sampler paths.
        source_path = source_entry.get("sampler_path")
        target_path = target_entry.get("sampler_path") or ""
        sc = make_service_client()
        source_client = sc.create_sampling_client(model_path=source_path)
        source_tok = source_client.get_tokenizer()
        target_client = FireworksSamplingClient(model=resolve_model_for_path(target_path))

        created = created_at or datetime.now(timezone.utc).isoformat()
        binding = progress_binding(
            source_entry=source_entry,
            target_entry=target_entry,
            suite=suite,
            provenance=provenance,
            depth=depth,
        )
        progress_file = progress_path(target_id, out_path)
        resumed_at, results_by_id = load_progress(
            progress_file, binding=binding, suite=suite
        )
        if resumed_at:
            created = resumed_at
        thresholds = suite["thresholds"]
        pending = [p for p in suite["positions"] if p["id"] not in results_by_id]
        status.update(
            step=len(results_by_id),
            phase=f"scoring {len(pending)} remaining",
            force=True,
        )
        fireworks_workers = max(1, 32 // workers)
        with sf.EnginePool(size=workers) as stockfish_pool:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _audit_position,
                        pos=pos,
                        source_client=source_client,
                        source_tokenizer=source_tok,
                        target_client=target_client,
                        stockfish_pool=stockfish_pool,
                        thresholds=thresholds,
                        depth=depth,
                        fireworks_workers=fireworks_workers,
                    ): pos["id"]
                    for pos in pending
                }
                for future in as_completed(futures):
                    pos_id = futures[future]
                    result = future.result()
                    results_by_id[pos_id] = result
                    ordered_partial = [
                        results_by_id[p["id"]]
                        for p in suite["positions"]
                        if p["id"] in results_by_id
                    ]
                    write_progress(
                        progress_file,
                        binding=binding,
                        created_at=created,
                        results=ordered_partial,
                    )
                    status.update(
                        step=len(results_by_id),
                        phase=f"scored {pos_id}",
                        metrics={
                            "positions_complete": len(results_by_id),
                            "positions_total": len(suite["positions"]),
                        },
                    )

        results = [results_by_id[p["id"]] for p in suite["positions"]]

        agg = aggregate(results, thresholds)
        all_complete = all(r.complete_legal_scores for r in results)
        decision = decide(
            agg,
            thresholds,
            provenance_complete,
            legal_scores_complete=all_complete,
        )

        evidence = build_evidence(
            source_entry=source_entry, target_entry=target_entry, suite=suite,
            suite_path=suite_path, provenance=provenance, results=results,
            aggregate_metrics=agg, decision=decision, created_at=created, depth=depth,
        )
        evidence = _finalize_evidence(evidence)
        path = write_evidence(evidence, target_id, out_path)
        parity_record = parity_metrics_record(
            evidence=evidence,
            evidence_path=path,
            provenance=provenance,
            suite=suite,
        )
        checkpoints.annotate_checkpoint(
            target_id,
            metrics=annotate_target_metrics(target_entry, parity_record),
        )
        checkpoints.annotate_checkpoint(
            source_id,
            metrics=annotate_source_metrics(source_entry, parity_record),
        )
        try:
            os.remove(progress_file)
        except FileNotFoundError:
            pass

        status.update(force=True, phase="done", metrics={
            "verdict": evidence["verdict"], "passed": evidence["passed"],
            "n_complete": agg.get("n_complete"),
        }, step=len(results))
        status.finish(note=f"verdict={evidence['verdict']} passed={evidence['passed']}")
        print(f"provider-parity: {evidence['verdict']} (passed={evidence['passed']}) -> {path}")
        return evidence
    except Exception as exc:  # noqa: BLE001
        status.fail(str(exc))
        raise


def _cli() -> int:
    """Env-driven CLI: SOURCE_CHECKPOINT_ID, TARGET_CHECKPOINT_ID,
    PROVENANCE_MANIFEST required; PARITY_OUTPUT / PARITY_DEPTH / PARITY_WORKERS
    optional. Does not promote anything -- writes evidence only."""
    source_id = os.environ.get("SOURCE_CHECKPOINT_ID")
    target_id = os.environ.get("TARGET_CHECKPOINT_ID")
    manifest = os.environ.get("PROVENANCE_MANIFEST")
    if not source_id or not target_id or not manifest:
        print(
            "provider_parity: set SOURCE_CHECKPOINT_ID, TARGET_CHECKPOINT_ID, "
            "and PROVENANCE_MANIFEST (optional: PARITY_OUTPUT, PARITY_DEPTH, "
            "PARITY_WORKERS)."
        )
        return 2
    depth = os.environ.get("PARITY_DEPTH")
    workers = os.environ.get("PARITY_WORKERS")
    evidence = run_audit(
        source_id=source_id,
        target_id=target_id,
        provenance_manifest=manifest,
        out_path=os.environ.get("PARITY_OUTPUT"),
        depth=int(depth) if depth else None,
        workers=int(workers) if workers else None,
    )
    return 0 if evidence.get("verdict") == "equivalent" else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
