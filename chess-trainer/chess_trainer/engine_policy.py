"""One shared construction of the shipped move policy (task #500).

The serving stack and the measurement stack drifted apart knob by knob: the
webapp shipped always-score + opening variance while the wide bench defaulted
to plain greedy and the Elo ladder played always-score *without* opening
variance. Nothing asserted parity, so a bench verdict could quietly measure a
policy nobody ships unless the operator remembered the right env vars by hand.

This module is the one place the serving knob set is composed:

* :func:`shipped_config` reads the same env knobs the webapp reads and returns
  the exact :class:`PolicyConfig` a serving process launched in this
  environment would play. The webapp, the wide bench and the Elo ladder all
  consume it.
* :func:`batch_always_score_policy` is the shipped terse policy in the batch
  shape the Elo ladder's lockstep runner consumes -- opening variance
  included, exactly as the webapp plays it.
* :func:`bench_policy_stamp` records the exact config a bench ran under and
  says on its face when it diverges from the shipped one. Measuring a
  different policy is allowed (campaigns pin their arms deliberately);
  measuring one *silently* is the bug this module exists to kill.

The individual knob readers stay where they always lived (``evaluate`` for
always-score, the finishing guards and the opening-variance knob values;
``search``/``ensemble`` for theirs) so nothing changes out from under the
modules that already import them. ``ENGINE_OPENING_VARIANCE`` is read *here*
because its only reader used to be an inline parse in the webapp -- exactly
the kind of single-consumer knob read that let the drift happen.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields

__all__ = [
    "PolicyConfig",
    "opening_variance_enabled",
    "shipped_config",
    "config_stamp",
    "divergence",
    "bench_policy_stamp",
    "batch_always_score_policy",
]

_OFF = ("0", "false", "no", "off", "")


def opening_variance_enabled() -> bool:
    """Serving-side opening variance (task #326): softmax-sample among
    near-best scored moves for the first ``ENGINE_OPENING_PLIES`` plies, pure
    argmax after. Default ON -- the same default the webapp ships."""
    return os.environ.get(
        "ENGINE_OPENING_VARIANCE", "1"
    ).strip().lower() not in _OFF


@dataclass(frozen=True)
class PolicyConfig:
    """The knob set that decides which move the shipped terse engine plays.

    One instance describes one policy: the webapp serves ``shipped_config()``,
    a bench stamps the instance it actually measured. Anything that re-ranks
    or re-picks moves belongs here; sampling/explain knobs that never change
    the chosen move do not."""

    always_score: bool          # echo-score every legal move, play the argmax
    opening_variance: bool      # softmax among near-best in the opening
    opening_plies: int
    opening_margin: float
    mate_guard: bool            # finishing guards (tasks #373/#386)
    draw_guard: bool
    draw_guard_material: float
    draw_guard_confine: int
    hang_guard: bool
    search: bool                # two-ply self-search (task #439; retired off)
    ensemble: bool              # multi-checkpoint ensemble (task #440; off)


def shipped_config() -> PolicyConfig:
    """The policy a serving process launched in THIS environment plays.

    Reads the very same knob readers the webapp reads -- if an operator
    deliberately changes a serving default globally, benches follow, and the
    stamp records the values either way."""
    from chess_trainer.ensemble import ensemble_enabled
    from chess_trainer.evaluate import (
        always_score_enabled,
        finishing_guard_report,
        opening_variance_knobs,
    )
    from chess_trainer.search import search_enabled

    guards = finishing_guard_report()
    plies, margin = opening_variance_knobs()
    return PolicyConfig(
        always_score=always_score_enabled(),
        opening_variance=opening_variance_enabled(),
        opening_plies=plies,
        opening_margin=margin,
        mate_guard=guards["mate_guard"],
        draw_guard=guards["draw_guard"],
        draw_guard_material=guards["draw_guard_material"],
        draw_guard_confine=guards["draw_guard_confine"],
        hang_guard=guards["hang_guard"],
        search=search_enabled(),
        ensemble=ensemble_enabled(),
    )


def config_stamp(cfg: PolicyConfig) -> dict:
    """JSON-safe dict of the exact knob values (for reports and registry)."""
    return asdict(cfg)


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    return str(v)


# Knobs that are inert unless their parent switch is on: reporting a
# divergence in ``opening_plies`` while neither side plays opening variance
# would be noise, not signal.
_INERT_UNLESS = {
    "opening_plies": "opening_variance",
    "opening_margin": "opening_variance",
    "draw_guard_material": "draw_guard",
    "draw_guard_confine": "draw_guard",
}


def divergence(measured: PolicyConfig, shipped: PolicyConfig | None = None) -> list[str]:
    """Human-readable list of knobs where ``measured`` differs from the
    shipped serving config. Empty list == parity."""
    if shipped is None:
        shipped = shipped_config()
    out: list[str] = []
    for f in fields(PolicyConfig):
        a, b = getattr(measured, f.name), getattr(shipped, f.name)
        if a == b:
            continue
        parent = _INERT_UNLESS.get(f.name)
        if parent and not (getattr(measured, parent) or getattr(shipped, parent)):
            continue
        out.append(f"{f.name}: {_fmt(a)} (shipped: {_fmt(b)})")
    return out


def bench_policy_stamp(
    measured: PolicyConfig,
    label: str,
    shipped: PolicyConfig | None = None,
    notes: tuple[str, ...] | list[str] = (),
) -> dict:
    """The policy block a bench writes into its report/annotation.

    ``shipped`` is the reference serving config (snapshot it BEFORE pinning
    a guard arm, or the pin masks its own divergence). ``notes`` carries
    divergences the config cannot encode (e.g. "sampled half is the retired
    vote policy"). ``shipped: true`` means byte-for-byte parity with the
    serving policy -- a verdict built on this bench measures the engine
    players face."""
    div = list(divergence(measured, shipped)) + [str(n) for n in notes]
    return {
        "label": label,
        **config_stamp(measured),
        "shipped": not div,
        "divergence": div,
    }


def batch_always_score_policy(
    sampling_client,
    tokenizer,
    cfg: PolicyConfig | None = None,
    *,
    max_workers: int = 8,
):
    """The shipped always-score policy in the Elo ladder's batch shape.

    Boards in a lockstep wave are scored concurrently (each
    ``constrained_terse_argmax`` call already fans its per-move echo scores
    out; the outer pool overlaps the boards themselves). Opening variance is
    applied per ``cfg`` -- the ladder used to omit it, silently rating a
    policy the webapp does not play (task #500)."""
    import concurrent.futures

    from chess_trainer.evaluate import PolicyMove, constrained_terse_argmax

    if cfg is None:
        cfg = shipped_config()
    ovar = cfg.opening_variance

    def policy(boards):
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(boards), max_workers) or 1
        ) as ex:
            moves = list(ex.map(
                lambda b: constrained_terse_argmax(
                    sampling_client, b, tokenizer=tokenizer,
                    opening_variance=ovar),
                boards,
            ))
        return [
            PolicyMove(move=m, from_model=True, forfeit=False, format_ok=True)
            for m in moves
        ]

    return policy
