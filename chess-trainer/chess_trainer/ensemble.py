"""
ensemble -- score the legal set with several different-lineage checkpoints
==========================================================================

Task #440. The shipped policy echo-scores every legal move with **one**
checkpoint and plays the argmax. This module lets a handful of checkpoints
from genuinely different lineages score the same legal set concurrently and
plays the argmax of their *combined* score. Design and pre-registered floors:
``docs/research/ENSEMBLE_DESIGN.md``.

This is not the retired vote. That was one model sampling several completions
and taking a majority -- it measured the model's own decoding noise. Here every
member is teacher-forced (zero sampling noise), so any disagreement between two
members is a real difference of opinion between two sets of weights.

Why normalisation is not optional
---------------------------------
:func:`evaluate.score_legal_moves` returns **total completion logprobs**. Those
are comparable within one position *for one model* and nothing else: each LoRA
has its own calibration and its own absolute scale, so summing raw scores
across adapters lets whichever member happens to be most confident dictate
every pick. Both combination rules therefore normalise per member, within the
position, before combining:

``zmean``     z-score each member's vector, then average. Keeps the *size* of a
              member's preference gap, in units of its own spread.
``rankmean``  average ranks (ties averaged) mapped to [0, 1], then average.
              Scale-free: only ordering survives, so one wildly-confident
              member cannot outvote three.

No learned or strength-weighted combination -- deliberately out of scope.

Never break a game
------------------
Everything is behind ``ENGINE_ENSEMBLE=1`` (default off). Members are wrapped
in the same resilient client the eval harnesses use (hung-session watchdog +
session recreation), each member call carries a wall-clock timeout, and **any**
member failure, timeout, or candidate-list mismatch degrades that ply to the
anchor's own scores -- i.e. exactly the shipped single-checkpoint policy. The
caller never has to handle an exception from here.

Env:
  ENGINE_ENSEMBLE           1 to enable (default 0)
  ENGINE_ENSEMBLE_MEMBERS   comma list of registry ids to add to the anchor
                            (default: the pre-registered roster)
  ENGINE_ENSEMBLE_RULE      zmean | rankmean (default zmean)
  ENGINE_ENSEMBLE_TIMEOUT_S wall-clock budget for the member wave, 0 disables
                            (default 45); a member that misses it is abandoned
                            -- never joined -- and the ply falls back whole
  ENGINE_ENSEMBLE_CONCURRENCY  members scored in flight (default: all of them)
"""

from __future__ import annotations

import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeout
from dataclasses import dataclass, field
from typing import Sequence

import chess

# The pre-registered roster (design doc section 2), minus the anchor: the
# anchor is whichever checkpoint the caller is already playing, so the same
# member list works for the webapp (anchor = pinned default) and for the
# ladder A/B (anchor = the checkpoint under test).
DEFAULT_MEMBERS: tuple[str, ...] = (
    "eg30_sft-ccbf713a",     # endgame-heavy composition, commscale line
    "abv_sft-f060a9ce",      # different parent + vintage (from scale30m_sft)
    "vote14_rl-fbf46f59",    # different training objective (RL, not SFT)
)

RULES = ("zmean", "rankmean")


# --------------------------------------------------------------------------- #
# Flags
# --------------------------------------------------------------------------- #
def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0", "false", "no", "off", "",
    )


def ensemble_enabled() -> bool:
    """Is multi-checkpoint scoring active? Default **off**: it ships behind a
    flag in task #440 regardless of the ladder result."""
    return _flag("ENGINE_ENSEMBLE", "0")


@dataclass(frozen=True)
class EnsembleKnobs:
    members: tuple[str, ...] = DEFAULT_MEMBERS
    rule: str = "zmean"
    timeout_s: float = 45.0
    concurrency: int = 4

    @property
    def size(self) -> int:
        """Members *including* the anchor -- the inference cost multiple."""
        return len(self.members) + 1


def ensemble_knobs() -> EnsembleKnobs:
    """Live knobs from the environment (see the design doc's table)."""
    raw = os.environ.get("ENGINE_ENSEMBLE_MEMBERS")
    members = (
        tuple(m.strip() for m in raw.split(",") if m.strip())
        if raw is not None else DEFAULT_MEMBERS
    )
    rule = os.environ.get("ENGINE_ENSEMBLE_RULE", "zmean").strip() or "zmean"
    if rule not in RULES:
        raise ValueError(f"unknown ENGINE_ENSEMBLE_RULE {rule!r}; pick one of {RULES}")
    return EnsembleKnobs(
        members=members,
        rule=rule,
        timeout_s=float(os.environ.get("ENGINE_ENSEMBLE_TIMEOUT_S", "45")),
        concurrency=max(1, int(os.environ.get(
            "ENGINE_ENSEMBLE_CONCURRENCY", str(max(1, len(members)))))),
    )


def ensemble_policy_label(knobs: EnsembleKnobs | None = None) -> str:
    """Suffix appended to the shipped-policy label when the ensemble is on.

    Policy labels gate rating comparability: an ensemble rung must never be
    merged with a one-model rung, so the label changes with every knob that
    changes which move gets played (the rule and the exact roster)."""
    if not ensemble_enabled():
        return ""
    k = knobs or ensemble_knobs()
    roster = "+".join(k.members) if k.members else "none"
    return f" + ensemble({k.rule}, anchor+{roster})"


def ensemble_report(knobs: EnsembleKnobs | None = None) -> dict:
    """The live ensemble configuration, for the engine's policy report."""
    on = ensemble_enabled()
    k = knobs or (ensemble_knobs() if on else EnsembleKnobs())
    return {
        "ensemble": on,
        "ensemble_rule": k.rule if on else None,
        "ensemble_members": list(k.members) if on else [],
        "ensemble_size": k.size if on else 1,
    }


# --------------------------------------------------------------------------- #
# Normalisation + combination
# --------------------------------------------------------------------------- #
def average_ranks(xs: Sequence[float]) -> list[float]:
    """1-based ranks of ``xs`` ascending, ties sharing their average rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def normalise(scores: Sequence[float], rule: str) -> list[float]:
    """One member's score vector, made comparable with the other members'.

    Higher is still better for both rules. A degenerate vector (one candidate,
    or every score identical) normalises to all-zeros: the member expressed no
    preference, so it must not tilt the combination either way."""
    n = len(scores)
    if n == 0:
        return []
    if rule == "zmean":
        if n == 1:
            return [0.0]
        mean = statistics.fmean(scores)
        sd = statistics.pstdev(scores)
        if not sd:
            return [0.0] * n
        return [(s - mean) / sd for s in scores]
    if rule == "rankmean":
        if n == 1:
            return [0.0]
        ranks = average_ranks(scores)
        return [(r - 1.0) / (n - 1) for r in ranks]
    raise ValueError(f"unknown combination rule {rule!r}; pick one of {RULES}")


def combine(vectors: Sequence[Sequence[float]], rule: str) -> list[float]:
    """Mean of the per-member normalised score vectors (higher is better).

    ``vectors`` are raw per-member scores, index-aligned over the same
    candidate list; they are normalised here so there is exactly one place
    that decides what "comparable" means."""
    vectors = [v for v in vectors if v]
    if not vectors:
        return []
    width = len(vectors[0])
    if any(len(v) != width for v in vectors):
        raise ValueError("ensemble members returned different-length score vectors")
    normed = [normalise(v, rule) for v in vectors]
    return [statistics.fmean(col) for col in zip(*normed)]


# --------------------------------------------------------------------------- #
# Member clients
# --------------------------------------------------------------------------- #
_CLIENTS: dict[str, dict] = {}
_CLIENTS_LOCK = threading.Lock()


def reset_clients() -> None:
    """Drop the member-client cache (tests, and after a registry change)."""
    with _CLIENTS_LOCK:
        _CLIENTS.clear()


def member_client(member_id: str) -> dict:
    """A cached ``{"id", "client", "tokenizer"}`` for one registry member.

    Built exactly like the eval harnesses' clients: a resilient Tinker client
    with the hung-session watchdog, because an ensemble runs several sampling
    sessions at once and a wedged one would otherwise stall every ply.
    Single-flight -- concurrent plies must not each build their own session."""
    with _CLIENTS_LOCK:
        cached = _CLIENTS.get(member_id)
    if cached is not None:
        return cached

    from chess_trainer import checkpoints

    entry = checkpoints.get_checkpoint(member_id)
    if entry is None:
        raise LookupError(f"ensemble member not in the registry: {member_id}")
    path = entry.get("sampler_path")
    if not path:
        raise LookupError(f"ensemble member {member_id} has no sampler_path")
    if not path.startswith("tinker://"):
        # River has no teacher-forced logprobs and the Fireworks deployments
        # were deleted (task #307), so neither can score a legal set today.
        raise LookupError(
            f"ensemble member {member_id} is not scorable ({path.split('://')[0]}://)"
        )

    from chess_trainer.tinker_io import ResilientSamplingClient

    with _CLIENTS_LOCK:  # single-flight: re-check, then build once
        cached = _CLIENTS.get(member_id)
        if cached is None:
            client = ResilientSamplingClient(model_path=path)
            cached = {
                "id": member_id,
                "client": client,
                "tokenizer": client.get_tokenizer(),
                "sampler_path": path,
            }
            _CLIENTS[member_id] = cached
    return cached


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
@dataclass
class EnsembleTelemetry:
    combined: bool = False
    members_used: list[str] = field(default_factory=list)
    members_failed: list[str] = field(default_factory=list)
    # Members never waited on because an earlier one already failed and the
    # whole ply was falling back to the anchor.
    members_skipped: list[str] = field(default_factory=list)
    rule: str = ""
    seconds: float = 0.0
    reason: str = ""


def ensemble_scores(
    board: chess.Board,
    *,
    anchor_client,
    anchor_tokenizer=None,
    anchor_id: str | None = None,
    knobs: EnsembleKnobs | None = None,
    scorer=None,
) -> tuple[list[str], list[float], EnsembleTelemetry]:
    """``(candidates, combined scores, telemetry)`` for one position.

    The anchor is whatever client the caller is already playing -- it is
    always a member, and it is also the fallback: if any other member raises,
    times out, or returns a candidate list that is not byte-identical to the
    anchor's, this returns the anchor's own scores and records why. That is
    the shipped single-checkpoint policy, so a degraded ply is a known policy
    rather than a broken one.

    ``scorer`` (``(client, board, tokenizer) -> (candidates, scores)``) is an
    injection point for tests; production always uses
    :func:`evaluate.score_legal_moves`, so there is one implementation of
    "what does this model think of these moves" per provider."""
    k = knobs or ensemble_knobs()
    tel = EnsembleTelemetry(rule=k.rule)
    t0 = time.monotonic()
    if scorer is None:
        from chess_trainer.evaluate import score_legal_moves

        scorer = score_legal_moves

    try:
        candidates, anchor_scores = scorer(anchor_client, board, anchor_tokenizer)
        tel.members_used.append(anchor_id or "anchor")
        if not k.members or len(candidates) < 2:
            tel.reason = ("no members configured" if not k.members
                          else "single candidate")
            return candidates, anchor_scores, tel

        def _one(member_id: str) -> list[float]:
            m = member_client(member_id)
            ucis, scores = scorer(m["client"], board, m["tokenizer"])
            if ucis != candidates:
                # Members share a base model and tokenizer, so this can only
                # mean a roster mistake -- combining by index would then be
                # combining different moves. Refuse loudly rather than quietly
                # play a mislabelled position.
                raise ValueError(
                    f"member {member_id} scored a different candidate list"
                )
            return scores

        vectors = [anchor_scores]
        # NOT a context manager: ``with ThreadPoolExecutor(...)`` runs
        # ``shutdown(wait=True)`` on exit, which would sit and wait for a hung
        # member anyway and quietly defeat the timeout. Instead the pool is
        # abandoned (``wait=False``) and a straggler thread finishes on its
        # own; its result is discarded. Worst case it bleeds a few metering
        # counts into the next move's cost window -- noise on an already
        # -failed ply, never a stalled game.
        pool = ThreadPoolExecutor(
            max_workers=min(k.concurrency, len(k.members)),
            thread_name_prefix="ensemble",
        )
        try:
            futures = {pool.submit(_one, m): m for m in k.members}
            # One wall-clock budget for the whole member wave (they run
            # concurrently, so this is the per-member guard the design doc
            # describes, plus a hard cap when concurrency < members).
            deadline = (time.monotonic() + k.timeout_s
                        if k.timeout_s > 0 else None)
            for fut, member_id in futures.items():
                if tel.members_failed:
                    tel.members_skipped.append(member_id)
                    continue  # falling back whole anyway -- don't keep waiting
                remaining = (None if deadline is None
                             else max(0.0, deadline - time.monotonic()))
                try:
                    vectors.append(fut.result(timeout=remaining))
                    tel.members_used.append(member_id)
                except Exception as exc:
                    kind = ("timeout" if isinstance(exc, _FutureTimeout)
                            else f"{type(exc).__name__}: {exc}")
                    tel.members_failed.append(member_id)
                    tel.reason = f"member {member_id} failed ({kind})"
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if tel.members_failed:
            # Fall back whole, not partially: a two-of-four ensemble is a
            # different policy from the one the ladder rated, and quietly
            # playing it would make the rating a lie.
            print(f"[ensemble] {tel.reason} -- falling back to the anchor "
                  "for this move")
            tel.members_used = [anchor_id or "anchor"]
            return candidates, anchor_scores, tel

        combined = combine(vectors, k.rule)
        tel.combined = True
        tel.reason = "ok"
        return candidates, combined, tel
    except Exception as exc:  # never let the ensemble break a game
        tel.reason = f"fallback to anchor: {type(exc).__name__}: {exc}"
        print(f"[ensemble] {tel.reason}")
        candidates, anchor_scores = scorer(anchor_client, board, anchor_tokenizer)
        tel.combined = False
        tel.members_used = [anchor_id or "anchor"]
        tel.members_failed = list(k.members)
        return candidates, anchor_scores, tel
    finally:
        tel.seconds = time.monotonic() - t0


__all__ = [
    "DEFAULT_MEMBERS",
    "RULES",
    "EnsembleKnobs",
    "EnsembleTelemetry",
    "average_ranks",
    "combine",
    "ensemble_enabled",
    "ensemble_knobs",
    "ensemble_policy_label",
    "ensemble_report",
    "ensemble_scores",
    "member_client",
    "normalise",
    "reset_clients",
]
