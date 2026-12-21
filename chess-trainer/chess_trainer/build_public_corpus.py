"""
build_public_corpus -- assemble the scaled SFT corpus from public data
======================================================================

Ties the two public sources together into one deduplicated SFT dataset in the
existing (prompt -> completion) format, so ``sft_train`` runs on it unchanged:

1. **General corpus** -- deep Stockfish best-move labels streamed from the public
   Lichess evaluations DB (:mod:`public_data_pipeline`). Opening/middlegame-heavy,
   human-game distribution, downloaded not self-scored.
2. **Endgame slice** -- perfect Syzygy tablebase labels for generated <=5-man
   conversion positions (:mod:`tablebase_pipeline`). The completion lever the
   human-game data is thin on.

Both are deduplicated by FEN (the endgame slice is deduped against the general
corpus too), and a composition report is printed so the scaling picture -- how
much each source contributes -- is visible before training.

Usage (from workspace root with PYTHONPATH=chess-trainer)::

    PUBLIC_MAX_POSITIONS=80000 PUBLIC_MIN_DEPTH=20 ENDGAME_POSITIONS=20000 \\
      python -u -m chess_trainer.build_public_corpus

Env vars:
  PUBLIC_MAX_POSITIONS  general-corpus rows to pull (default 80000)
  PUBLIC_MIN_DEPTH      minimum Stockfish depth for a general label (default 20)
  ENDGAME_POSITIONS     tablebase endgame rows to generate (default 20000)
  CORPUS_OUT            output JSONL path (default artifacts/public_sft_dataset.jsonl)
  ENDGAME_ONLY / GENERAL_ONLY  build just one source (for ablation)
"""

from __future__ import annotations

import os

import chess

from chess_trainer import public_data_pipeline as general
from chess_trainer import tablebase_pipeline as endgame


DEFAULT_CORPUS_PATH = "chess-trainer/artifacts/public_sft_dataset.jsonl"


def _piece_count(fen: str) -> int:
    board_part = fen.split()[0]
    return sum(1 for c in board_part if c.isalpha())


def _require_tablebases(syzygy_path: str) -> None:
    """Fail loudly if the Syzygy set isn't actually on disk.

    Opening an empty tablebase directory does *not* raise -- it just probes
    nothing and every position is skipped, so the endgame slice silently
    collapses to zero rows and the "general + endgame" corpus degrades to
    general-only. We refuse to build in that state: the endgame slice is a
    deliberate, load-bearing part of the corpus, not best-effort. ``optimal_move``
    needs both WDL (``.rtbw``) and DTZ (``.rtbz``) tables, so require both."""
    try:
        files = os.listdir(syzygy_path)
    except FileNotFoundError:
        files = []
    have_wdl = any(f.endswith(".rtbw") and os.path.getsize(os.path.join(syzygy_path, f)) > 0 for f in files)
    have_dtz = any(f.endswith(".rtbz") and os.path.getsize(os.path.join(syzygy_path, f)) > 0 for f in files)
    if not (have_wdl and have_dtz):
        raise RuntimeError(
            f"No usable Syzygy tablebases in {syzygy_path!r} "
            f"(WDL present={have_wdl}, DTZ present={have_dtz}). The endgame slice "
            f"cannot be built. Run tablebase_pipeline.ensure_tablebases() first, "
            f"set SYZYGY_PATH to a populated directory, or pass GENERAL_ONLY=1 to "
            f"build the general corpus alone -- refusing to silently ship a "
            f"general-only corpus when an endgame slice was requested."
        )


def build(
    out_path: str | None = None,
    *,
    max_general: int | None = None,
    min_depth: int | None = None,
    num_endgame: int | None = None,
) -> dict:
    out_path = out_path or os.environ.get("CORPUS_OUT", DEFAULT_CORPUS_PATH)
    max_general = max_general if max_general is not None else int(
        os.environ.get("PUBLIC_MAX_POSITIONS", "80000")
    )
    min_depth = min_depth if min_depth is not None else int(
        os.environ.get("PUBLIC_MIN_DEPTH", "20")
    )
    num_endgame = num_endgame if num_endgame is not None else int(
        os.environ.get("ENDGAME_POSITIONS", "20000")
    )
    general_only = os.environ.get("GENERAL_ONLY") == "1"
    endgame_only = os.environ.get("ENDGAME_ONLY") == "1"
    syzygy_path = os.environ.get("SYZYGY_PATH", endgame.DEFAULT_SYZYGY_PATH)
    want_endgame = (not general_only) and num_endgame > 0

    # Guarantee the endgame slice can actually be built *before* writing anything,
    # so a missing tablebase set fails fast instead of silently degrading the
    # "general + endgame" corpus to general-only.
    if want_endgame:
        endgame.ensure_tablebases(syzygy_path)
        _require_tablebases(syzygy_path)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    seen: set[str] = set()
    n_general = 0
    n_endgame = 0
    piece_hist: dict[int, int] = {}

    with open(out_path, "w") as f:
        if not endgame_only:
            print("== General corpus (public Lichess evaluations) ==")
            for ex in general.generate_examples(
                max_positions=max_general, min_depth=min_depth, seen_fens=seen
            ):
                f.write(ex.to_json() + "\n")
                n_general += 1
                pc = _piece_count(ex.fen)
                piece_hist[pc] = piece_hist.get(pc, 0) + 1
        if want_endgame:
            print("\n== Endgame slice (Syzygy tablebases) ==")
            for ex in endgame.generate_examples(
                num_positions=num_endgame, syzygy_path=syzygy_path, seen_fens=seen
            ):
                f.write(ex.to_json() + "\n")
                n_endgame += 1
                pc = _piece_count(ex.fen)
                piece_hist[pc] = piece_hist.get(pc, 0) + 1

    # A requested endgame slice that produced no rows means the tablebase set was
    # unusable or generation stalled -- refuse the partial (general-only) corpus
    # rather than let it masquerade as "general + endgame".
    if want_endgame and n_endgame == 0:
        try:
            os.remove(out_path)
        except OSError:
            pass
        raise RuntimeError(
            f"Requested {num_endgame} endgame rows but generated 0 -- the Syzygy "
            f"slice failed (check {syzygy_path!r}). Refusing to write a "
            f"general-only corpus under an endgame-inclusive build."
        )

    total = n_general + n_endgame
    report = {
        "out_path": out_path,
        "general_rows": n_general,
        "endgame_rows": n_endgame,
        "total_rows": total,
        "endgame_fraction": round(n_endgame / total, 4) if total else 0.0,
        "piece_count_hist": dict(sorted(piece_hist.items())),
        "endgame_positions_le5": sum(v for k, v in piece_hist.items() if k <= 5),
    }
    print("\n== Corpus composition ==")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return report


if __name__ == "__main__":
    build()
