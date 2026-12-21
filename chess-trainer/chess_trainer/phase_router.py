"""
phase_router -- pick the phase specialist for the position in front of you
===========================================================================

Task #441's serving half. :mod:`chess_trainer.game_phase` says *which phase*
a position is; this module says *which checkpoint* plays it, and owns the three
places that need to ask:

* the webapp / Lichess bridge (``webapp.server._engine_move``),
* the wide bench, so the router can be graded as a policy rather than assumed,
* the Elo ladder, same reason.

Everything here is **off by default**. The router only exists when
``ENGINE_PHASE_ROUTER=1`` (serving) or an explicit spec is handed to a bench.
Shipping it on is deliberately out of scope for #441: this task measures it.

The contract
------------
A *spec* names one checkpoint per phase plus the generalist fallback::

    opening=<id-or-path>,middlegame=<id>,endgame=<id>,fallback=<id>

Any phase left out falls back to the generalist, so a two-specialist
configuration is expressible without a special case. ``fallback`` is
mandatory -- the whole design is "specialist where we have one, generalist
everywhere else", and a router with no floor would silently forfeit the
control's strength.

At serving the spec can also be assembled from the registry: entries annotated
with ``metrics.phase_specialist = {"phase": ..., "campaign": ...}`` are picked
up automatically (newest per phase), so turning the flag on after a campaign
needs no id-copying. Explicit env ids always win over the registry scan.

Guards are untouched by design. The router chooses a *client*; the move is then
produced by exactly the same shipped policy (``constrained_terse_argmax`` +
``finishing_guard_keep``) as before. Nothing here may reorder or veto a move.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

import chess

from chess_trainer.game_phase import PHASES, phase_of

# The registry key a campaign stamps on a specialist so the router can find it.
SPECIALIST_METRIC = "phase_specialist"

# Serving flag. Off unless explicitly enabled -- #441 does not ship the router.
ROUTER_FLAG = "ENGINE_PHASE_ROUTER"
# Per-phase serving overrides, e.g. ENGINE_PHASE_CKPT_OPENING=<registry id>.
_ENV_PREFIX = "ENGINE_PHASE_CKPT_"
_ENV_FALLBACK = "ENGINE_PHASE_CKPT_FALLBACK"


def router_enabled() -> bool:
    """Is phase routing switched on for this process? Default: no."""
    return os.environ.get(ROUTER_FLAG, "0") == "1"


# --------------------------------------------------------------------------- #
# Specs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RouterSpec:
    """One checkpoint per phase, plus the generalist floor."""

    fallback: str
    specialists: dict[str, str] = field(default_factory=dict)

    def target(self, phase: str) -> str:
        """The checkpoint that plays ``phase`` (generalist when unspecialised)."""
        return self.specialists.get(phase, self.fallback)

    def targets(self) -> dict[str, str]:
        return {p: self.target(p) for p in PHASES}

    def distinct_targets(self) -> list[str]:
        seen: list[str] = []
        for t in [self.fallback, *(self.target(p) for p in PHASES)]:
            if t not in seen:
                seen.append(t)
        return seen

    def as_dict(self) -> dict:
        return {"fallback": self.fallback, "specialists": dict(self.specialists),
                "routes": self.targets()}

    def encode(self) -> str:
        parts = [f"{p}={self.specialists[p]}" for p in PHASES if p in self.specialists]
        parts.append(f"fallback={self.fallback}")
        return ",".join(parts)


def parse_spec(spec: str) -> RouterSpec:
    """Parse ``opening=..,middlegame=..,endgame=..,fallback=..``.

    Raises on an unknown key or a missing fallback rather than routing to a
    checkpoint nobody asked for."""
    specialists: dict[str, str] = {}
    fallback = ""
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"router spec entry {chunk!r} is not key=value")
        key, value = (s.strip() for s in chunk.split("=", 1))
        if key == "fallback":
            fallback = value
        elif key in PHASES:
            if value:
                specialists[key] = value
        else:
            raise ValueError(
                f"unknown router spec key {key!r} (expected one of "
                f"{', '.join(PHASES)}, fallback)"
            )
    if not fallback:
        raise ValueError("router spec needs a fallback= generalist checkpoint")
    return RouterSpec(fallback=fallback, specialists=specialists)


def spec_from_registry(campaign: str | None = None) -> RouterSpec | None:
    """Assemble a spec from ``metrics.phase_specialist`` registry annotations.

    Picks the newest non-archived entry per phase, and the newest entry marked
    ``phase: "general"`` as the fallback. Returns ``None`` when no generalist
    is registered -- a router without its floor is not a configuration we are
    willing to guess at."""
    from chess_trainer import checkpoints

    best: dict[str, dict] = {}
    for entry in checkpoints.list_checkpoints():
        marker = (entry.get("metrics") or {}).get(SPECIALIST_METRIC) or {}
        phase = marker.get("phase")
        if not phase:
            continue
        if campaign and marker.get("campaign") != campaign:
            continue
        prev = best.get(phase)
        if prev is None or str(entry.get("created", "")) >= str(prev.get("created", "")):
            best[phase] = entry
    general = best.get("general")
    if not general:
        return None
    return RouterSpec(
        fallback=general["id"],
        specialists={p: best[p]["id"] for p in PHASES if p in best},
    )


def serving_spec() -> RouterSpec | None:
    """The spec the *webapp* should route with, or ``None`` to route nothing.

    Env ids win; otherwise the registry scan. Returns ``None`` when the flag is
    off, when no generalist is resolvable, or when the spec would route every
    phase to the same checkpoint (a no-op router is worse than no router --
    it looks like routing in the logs while changing nothing)."""
    if not router_enabled():
        return None
    env_specialists = {
        p: os.environ[_ENV_PREFIX + p.upper()].strip()
        for p in PHASES
        if os.environ.get(_ENV_PREFIX + p.upper(), "").strip()
    }
    fallback = os.environ.get(_ENV_FALLBACK, "").strip()
    campaign = os.environ.get("ENGINE_PHASE_CAMPAIGN", "").strip() or None
    if env_specialists and fallback:
        spec = RouterSpec(fallback=fallback, specialists=env_specialists)
    else:
        spec = spec_from_registry(campaign)
        if spec is None:
            return None
        if env_specialists:
            spec = RouterSpec(fallback=fallback or spec.fallback,
                              specialists={**spec.specialists, **env_specialists})
        elif fallback:
            spec = RouterSpec(fallback=fallback, specialists=spec.specialists)
    if len(spec.distinct_targets()) <= 1:
        return None
    return spec


def route(board: chess.Board, spec: RouterSpec) -> tuple[str, str]:
    """``(phase, checkpoint)`` for this position. The whole routing rule."""
    phase = phase_of(board)
    return phase, spec.target(phase)


# --------------------------------------------------------------------------- #
# Bench/ladder side: one sampling client per distinct target, dispatched
# per board. Built lazily so a spec that never reaches a phase never pays for
# that client.
# --------------------------------------------------------------------------- #
class RoutedClients:
    """Sampling clients for a spec, resolved and cached by checkpoint id.

    Benching the router means playing games where *different plies use
    different weights*. Every eval entry point in the tree is written around a
    single ``sampling_client``; this is the object that replaces it. It resolves
    registry ids to sampler paths, builds one client per distinct target
    through the same ``elo_ladder._make_client`` the single-checkpoint benches
    use (so provider checks are identical), and hands out
    ``(client, tokenizer)`` for a board.

    Thread-safe: the ladder and the wide bench fan boards out across a thread
    pool, and two threads hitting a cold phase at once must not build the same
    client twice."""

    def __init__(self, spec: RouterSpec) -> None:
        self.spec = spec
        self._clients: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self.route_counts: dict[str, int] = {p: 0 for p in PHASES}

    # -- resolution ---------------------------------------------------------
    @staticmethod
    def resolve_path(target: str) -> str:
        """A registry id becomes its sampler path; a path passes through."""
        if "://" in target:
            return target
        from chess_trainer import checkpoints

        entry = checkpoints.get_checkpoint(target)
        if not entry:
            raise SystemExit(f"phase router: checkpoint id not found: {target}")
        path = entry.get("sampler_path")
        if not path:
            raise SystemExit(f"phase router: {target} has no sampler_path")
        return path

    def _client_for_target(self, target: str):
        with self._lock:
            hit = self._clients.get(target)
        if hit is not None:
            return hit
        from chess_trainer.elo_ladder import _make_client

        client = _make_client(self.resolve_path(target))
        pair = (client, client.get_tokenizer())
        with self._lock:
            # Another thread may have won the race; keep whichever landed
            # first so the two never diverge mid-game.
            pair = self._clients.setdefault(target, pair)
        return pair

    def warm(self) -> None:
        """Build every client up front (fail fast on a bad id before a bench)."""
        for target in self.spec.distinct_targets():
            self._client_for_target(target)

    # -- dispatch -----------------------------------------------------------
    def for_board(self, board: chess.Board):
        """``(client, tokenizer, phase, target)`` for this position."""
        phase, target = route(board, self.spec)
        with self._lock:
            self.route_counts[phase] = self.route_counts.get(phase, 0) + 1
        client, tokenizer = self._client_for_target(target)
        return client, tokenizer, phase, target

    def routing_metrics(self) -> dict:
        total = sum(self.route_counts.values())
        return {
            "spec": self.spec.as_dict(),
            "plies_by_phase": dict(self.route_counts),
            "share_by_phase": {
                p: round(n / total, 4) for p, n in self.route_counts.items()
            } if total else {},
            "counts_note": (
                "plies this process routed, pooled across every policy it ran "
                "(a bench half restored from cache contributes nothing) -- "
                "context for the phase mix, not a per-half measurement"
            ),
        }


# --------------------------------------------------------------------------- #
# Policies -- the router graded exactly like a single checkpoint would be
# --------------------------------------------------------------------------- #
def routed_greedy_policy(routed: RoutedClients, config, *, rescue: bool = False):
    """The strict single-sample T=0 policy, client chosen per position.

    This is the half the campaign benches, because every historical wide bench
    in this project reports greedy + sampled -- routing has to be readable on
    the same axes as the runs it is being argued against, not on a bespoke
    metric. An illegal move forfeits exactly as it does for one checkpoint
    (``rescue`` swaps in the constrained argmax-legal fallback instead)."""
    from chess_trainer.evaluate import (
        PolicyMove,
        constrained_terse_argmax,
        model_move,
    )

    def policy(board: chess.Board) -> PolicyMove:
        client, tokenizer, _, _ = routed.for_board(board)
        parsed = model_move(client, tokenizer, board, config)
        if parsed.legal and parsed.move is not None:
            return PolicyMove(move=parsed.move, from_model=True, forfeit=False,
                              format_ok=parsed.format_ok)
        if rescue:
            move = constrained_terse_argmax(client, board, tokenizer=tokenizer)
            return PolicyMove(move=move, from_model=True, forfeit=False,
                              format_ok=False)
        return PolicyMove(move=None, from_model=False, forfeit=True)

    return policy


def routed_argmax_policy(routed: RoutedClients, config, *, opening_variance: bool = False):
    """The shipped always-score policy, with the client chosen per position.

    Byte-identical to ``evaluate.argmax_legal_policy`` in everything except
    *which weights* score the legal moves -- same echo-scoring, same finishing
    guards, same argmax. That is the point: the only variable under test is
    routing."""
    from chess_trainer.evaluate import PolicyMove, constrained_terse_argmax

    def policy(board: chess.Board) -> PolicyMove:
        client, tokenizer, _, _ = routed.for_board(board)
        move = constrained_terse_argmax(client, board, tokenizer=tokenizer,
                                        opening_variance=opening_variance)
        return PolicyMove(move=move, from_model=True, forfeit=False, format_ok=True)

    return policy


def routed_sampled_policy(routed: RoutedClients, config, *,
                          n_samples: int | None = None,
                          temperature: float | None = None):
    """The best-of-N legal vote, with the client chosen per position."""
    from chess_trainer.evaluate import PolicyMove, sampled_model_move

    n = config.eval_sampled_samples if n_samples is None else n_samples
    temp = config.eval_sampled_temperature if temperature is None else temperature

    def policy(board: chess.Board) -> PolicyMove:
        client, tokenizer, _, _ = routed.for_board(board)
        sm = sampled_model_move(client, tokenizer, board, config,
                                n_samples=n, temperature=temp)
        if sm.move is None:
            return PolicyMove(move=None, from_model=False, forfeit=True)
        return PolicyMove(move=sm.move, from_model=True, forfeit=False,
                          format_ok=sm.format_ok)

    return policy


def routed_batch_policy(routed: RoutedClients, config, *, workers: int = 8,
                        opening_variance: bool = False):
    """Batched always-score policy for the Elo ladder's lockstep runner.

    The ladder answers a whole wave of boards per iteration. Boards in one wave
    can be in different phases, so they cannot share a single batched sampling
    call the way a single-checkpoint policy does; instead each board is scored
    concurrently in a thread pool -- the same shape the ladder already uses for
    its own always-score policy. ``opening_variance`` follows the shipped
    serving knob (task #500) so a routed rating measures the same policy shape
    as a single-checkpoint one."""
    import concurrent.futures

    from chess_trainer.evaluate import PolicyMove, constrained_terse_argmax

    def policy(boards: list[chess.Board]) -> list[PolicyMove]:
        def one(board: chess.Board) -> PolicyMove:
            client, tokenizer, _, _ = routed.for_board(board)
            move = constrained_terse_argmax(client, board, tokenizer=tokenizer,
                                            opening_variance=opening_variance)
            return PolicyMove(move=move, from_model=True, forfeit=False,
                              format_ok=True)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(boards), workers) or 1
        ) as ex:
            return list(ex.map(one, boards))

    return policy
