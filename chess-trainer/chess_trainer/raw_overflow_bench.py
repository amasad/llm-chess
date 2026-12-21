"""Record the wide-bench evidence that unlocks promoting a raw-overflow checkpoint.

The corpus builder's CoT blend tops up a short commentary slice with raw prose
chunks by default (``COT_FILL=raw`` -- see ``cot_blend.py`` and
docs/research/RAWTEXT_VERDICT.md). That verdict was proven with the FULL slice
swapped at continuation scale; a *mixture* of structured + raw rows inside one
blend has never been through a training A/B. So the first checkpoint trained
on a shortfall-triggered corpus must not silently become the live engine:
:func:`chess_trainer.checkpoints.set_default` fails closed
(:class:`~chess_trainer.checkpoints.RawOverflowGateError`) until a wide bench
(>= ``RAW_OVERFLOW_MIN_GAMES`` games under the shipped always-score policy)
has been run, compared against the parent lineage, and recorded here.

Usage, after running the wide bench and reading its numbers::

    python -m chess_trainer.raw_overflow_bench <checkpoint_id> \\
        --games 50 --match 0.31 --always-score \\
        --parent-id <parent_ckpt_id> --parent-match 0.29

``--always-score`` is a required attestation: numbers alone cannot prove which
policy the bench used, so the recorder must say so explicitly.

A match-score drop of more than ``REGRESSION_NOISE`` (0.14 -- the paired-bench
noise band established by the CoT-regularizer A/B) versus the parent refuses
to record a pass: per the pre-registered fallback in RAWTEXT_VERDICT.md,
rebuild the corpus with ``COT_FILL=repeat`` instead of promoting.
``--accept-regression --note "..."`` is the explicit, audited override.
"""

from __future__ import annotations

import argparse
import time

from chess_trainer import checkpoints
from chess_trainer.checkpoints import RAW_OVERFLOW_MIN_GAMES

# Match-score differences within this band are bench noise, not signal (the
# fixed-budget CoT-regularizer A/B put the paired 50-game noise floor here).
REGRESSION_NOISE = 0.14

# Tolerance so a delta of exactly -REGRESSION_NOISE (which the float grid may
# represent a hair below) still counts as "within noise", never a regression.
_EPS = 1e-9


def build_evidence(
    entry: dict,
    *,
    games: int,
    match_score: float,
    always_score: bool,
    parent_id: str | None = None,
    parent_match_score: float | None = None,
    accept_regression: bool = False,
    note: str | None = None,
) -> dict:
    """Validate the bench numbers and build the gate's evidence record.

    Raises ``ValueError`` instead of writing junk evidence: a too-small bench,
    a non-always-score policy, a missing parent comparison without an
    explanatory note, or a beyond-noise regression (unless explicitly accepted
    with a note) are all refused here, so ``metrics.raw_overflow_bench`` only
    ever contains records the promotion gate would honor.
    """
    ckpt_id = entry.get("id")
    if not isinstance(games, int) or isinstance(games, bool) or games < RAW_OVERFLOW_MIN_GAMES:
        raise ValueError(
            f"games={games!r}: the raw-overflow gate needs a wide bench of "
            f">= {RAW_OVERFLOW_MIN_GAMES} games; run more games instead of "
            "recording a narrow one."
        )
    if always_score is not True:
        raise ValueError(
            "the bench must be run under the shipped always-score policy and "
            "attested with always_score=True (--always-score)."
        )
    clean_note = note.strip() if isinstance(note, str) else ""

    delta = None
    accepted = False
    if parent_match_score is None:
        if not clean_note:
            raise ValueError(
                "no parent-lineage comparison given: pass --parent-match "
                "(and --parent-id), or --note explaining why no parent bench "
                "exists (e.g. first of a new lineage)."
            )
    else:
        delta = round(float(match_score) - float(parent_match_score), 4)
        if delta < -(REGRESSION_NOISE + _EPS):
            if not accept_regression:
                raise ValueError(
                    f"match {match_score} vs parent {parent_match_score} is a "
                    f"regression beyond noise (delta {delta}, band "
                    f"+/-{REGRESSION_NOISE}). Per RAWTEXT_VERDICT.md, rebuild "
                    "the corpus with COT_FILL=repeat instead of promoting; "
                    "--accept-regression --note '...' is the audited override."
                )
            if not clean_note:
                raise ValueError(
                    "--accept-regression requires --note explaining why the "
                    "regression is acceptable."
                )
            accepted = True

    return {
        "checkpoint_id": ckpt_id,
        "sampler_path": entry.get("sampler_path"),
        "passed": True,
        "verdict": "pass",
        "games": games,
        "match_score": float(match_score),
        "always_score": True,
        "parent_id": parent_id,
        "parent_match_score": (
            float(parent_match_score) if parent_match_score is not None else None
        ),
        "delta_vs_parent": delta,
        "regression_noise": REGRESSION_NOISE,
        "accepted_regression": accepted,
        "note": clean_note or None,
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m chess_trainer.raw_overflow_bench",
        description=(
            "Record the wide-bench evidence that lets set_default promote a "
            "checkpoint whose corpus used raw-text overflow fill."
        ),
    )
    p.add_argument("checkpoint_id", help="registry id of the benched checkpoint")
    p.add_argument("--games", type=int, required=True, help="games in the wide bench")
    p.add_argument(
        "--match", type=float, required=True, help="bench match score (0..1)"
    )
    p.add_argument(
        "--always-score",
        action="store_true",
        required=True,
        help="attest the bench ran under the shipped always-score policy",
    )
    p.add_argument("--parent-id", default=None, help="parent-lineage checkpoint id")
    p.add_argument(
        "--parent-match",
        type=float,
        default=None,
        help="parent lineage's comparable wide-bench match score",
    )
    p.add_argument(
        "--accept-regression",
        action="store_true",
        help="record a pass despite a beyond-noise regression (requires --note)",
    )
    p.add_argument(
        "--note",
        default=None,
        help="context note; required when accepting a regression or skipping "
        "the parent comparison",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    entry = checkpoints.get_checkpoint(args.checkpoint_id)
    if entry is None:
        raise SystemExit(
            f"No checkpoint with id {args.checkpoint_id!r} in the registry."
        )

    marker = checkpoints._find_raw_overflow_marker(entry.get("metrics") or {})
    if marker is None:
        print(
            f"note: {args.checkpoint_id} carries no raw-overflow corpus marker "
            "-- the promotion gate would not have blocked it; recording the "
            "bench anyway is harmless."
        )

    try:
        evidence = build_evidence(
            entry,
            games=args.games,
            match_score=args.match,
            always_score=args.always_score,
            parent_id=args.parent_id,
            parent_match_score=args.parent_match,
            accept_regression=args.accept_regression,
            note=args.note,
        )
    except ValueError as exc:
        raise SystemExit(f"refusing to record: {exc}")

    checkpoints.merge_metrics(
        args.checkpoint_id, {"raw_overflow_bench": evidence}
    )
    delta = evidence.get("delta_vs_parent")
    vs = (
        f"delta vs parent {delta:+.4f} (noise band +/-{REGRESSION_NOISE})"
        if delta is not None
        else "no parent comparison (note recorded)"
    )
    print(
        f"raw-overflow bench recorded for {args.checkpoint_id}: "
        f"{args.games} games, match {args.match}, {vs}. "
        "set_default() will now pass the raw-overflow gate "
        "(other promotion gates still apply)."
    )


if __name__ == "__main__":
    main()
