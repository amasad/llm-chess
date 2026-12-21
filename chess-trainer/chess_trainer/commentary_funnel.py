"""
commentary_funnel.py -- per-stage rejection counters for the commentary lanes
============================================================================

Every commentary harvester (structured PGN archives, the Lichess crawl, the
video-transcript lane) throws away far more material than it keeps, and until
now the only visible numbers were "games parsed" and "rows kept". That made
every yield question unanswerable: when a pass kept 52 rows out of 622 videos,
nobody could say whether the loss was upstream (no source match), midstream
(the quality gate) or downstream (position dedup / engine grading).

This module is the one place that accounting lives.

* ``Funnel``          -- ordered, named counters plus a per-source breakdown.
                         ``bump(stage, n, src=...)`` is the only write path;
                         ``render()`` prints the funnel top to bottom with the
                         survival rate at each step, and ``yield_table()``
                         renders the per-source yield table.
* ``STAGES``          -- the canonical stage order, shared by all lanes so two
                         harvests are comparable.
* ``classify_comment`` lives in ``commentary_cot_pipeline`` (it needs the gate
                         regexes); this module only counts what it returns.

A funnel is a plain JSON document on disk, so a harvest that is interrupted
and resumed accumulates into the same file, and the final report is built from
data rather than from memory of what the log said.

Thresholds are NOT this module's business. It counts rejections; the gate that
produces them is frozen (see docs/research/COT_AB_VERDICT.md) so that every
slice version stays comparable.
"""

from __future__ import annotations

import json
import os
import time

# The canonical funnel, top to bottom. Lanes use the subset that applies to
# them; rendering follows this order so any two reports line up. Stages not
# listed here still work (they render after the known ones, in insertion
# order) -- the list is for readability, not validation.
STAGES: tuple[str, ...] = (
    # --- acquisition ---------------------------------------------------
    "docs_seen",            # source records read (jsonl lines, PGN files, videos)
    "docs_empty",           # blank / unparseable container
    "games_seen",           # PGN game headers encountered
    "games_corrupt",        # python-chess could not parse the game
    "games_variant",        # non-standard variant, skipped
    "games_illegal",        # mainline contains an illegal move -> game dropped
    "games_parsed",         # games that survived to move iteration
    "games_annotated",      # games with >=1 non-empty comment anywhere
    # --- video-lane acquisition ----------------------------------------
    "videos_seen",
    "no_transcript",
    "transcript_blocked",
    "no_move_mentions",
    "no_game_match",
    "aligned",
    # --- comment gate (thresholds frozen) -------------------------------
    "moves_seen",
    "comments_seen",        # non-empty after clean_comment()
    "reject_nag",           # comment annotates a mistake (?, ??, ?!, worst)
    "reject_ply_cap",       # past COMMENTARY_MAX_PLY
    "reject_length",        # <40 or >600 chars
    "reject_nonascii",      # >5% non-ASCII
    "reject_chatter",       # subscribe / this study / next chapter ...
    "reject_no_position_ref",  # no square, no SAN, <2 plan terms
    "candidates",           # rows that passed the gate
    # --- dedup ----------------------------------------------------------
    "dedup_within_run",     # FEN already seen in this harvest
    "dedup_vs_prior",       # FEN already in an earlier slice version
    "unique_candidates",
    # --- engine grading (threshold frozen at cp<=15, depth 12) ----------
    "prior_graded_kept",      # skipped: an earlier log already graded it a keeper
    "prior_graded_rejected",  # skipped: an earlier log already rejected it
    "graded",
    "grade_error",          # engine returned nothing usable
    "reject_cp_loss",       # played move worse than COMMENTARY_MAX_CP_LOSS
    "kept",                 # rows in the final slice
)

_STAGE_ORDER = {s: i for i, s in enumerate(STAGES)}

# Stages that represent material *surviving*, used to draw the funnel spine.
# Everything else is a leak off the side.
SPINE = (
    "docs_seen", "games_seen", "games_parsed", "games_annotated",
    "videos_seen", "aligned",
    "moves_seen", "comments_seen", "candidates", "unique_candidates",
    "graded", "kept",
)


class Funnel:
    """Ordered stage counters with a per-source breakdown, persisted as JSON.

    ``bump("candidates", src="gameknot")`` increments both the global counter
    and gameknot's copy of it, so the funnel answers "where did material die"
    and the yield table answers "which source paid" from the same writes.
    """

    def __init__(self, name: str, path: str | None = None):
        self.name = name
        self.path = path
        self.counts: dict[str, int] = {}
        self.sources: dict[str, dict[str, int]] = {}
        self.meta: dict[str, dict] = {}   # per-source provenance
        self.started = time.time()

    # ------------------------------------------------------------------ #
    def bump(self, stage: str, n: int = 1, src: str | None = None) -> None:
        if n == 0:
            return
        self.counts[stage] = self.counts.get(stage, 0) + n
        if src:
            self.sources.setdefault(src, {})
            self.sources[src][stage] = self.sources[src].get(stage, 0) + n

    def get(self, stage: str, src: str | None = None) -> int:
        if src is None:
            return self.counts.get(stage, 0)
        return self.sources.get(src, {}).get(stage, 0)

    def note_source(self, src: str, **fields) -> None:
        """Record provenance for a source (url, bytes, licence note, cost)."""
        self.sources.setdefault(src, {})
        self.meta.setdefault(src, {}).update(fields)

    def merge(self, other: "Funnel") -> None:
        for stage, n in other.counts.items():
            self.counts[stage] = self.counts.get(stage, 0) + n
        for src, counts in other.sources.items():
            dst = self.sources.setdefault(src, {})
            for stage, n in counts.items():
                dst[stage] = dst.get(stage, 0) + n
        for src, m in other.meta.items():
            self.meta.setdefault(src, {}).update(m)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "counts": self.counts,
            "sources": self.sources,
            "meta": self.meta,
            "elapsed_s": round(time.time() - self.started, 1),
        }

    def save(self, path: str | None = None) -> str | None:
        """Persist to JSON. A pathless funnel (tests, ad-hoc probes) is a no-op."""
        path = path or self.path
        if not path:
            return None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=False,
                      allow_nan=False)
        os.replace(tmp, path)
        self.path = path
        return path

    @classmethod
    def load(cls, path: str, name: str | None = None) -> "Funnel":
        f = cls(name or os.path.basename(path), path)
        if os.path.exists(path):
            try:
                with open(path) as fh:
                    d = json.load(fh)
            except (json.JSONDecodeError, OSError):
                return f
            f.name = d.get("name", f.name)
            f.counts = {k: int(v) for k, v in (d.get("counts") or {}).items()}
            f.sources = {s: {k: int(v) for k, v in c.items()}
                         for s, c in (d.get("sources") or {}).items()}
            f.meta = d.get("meta") or {}
        return f

    # ------------------------------------------------------------------ #
    def _ordered(self, counts: dict[str, int]) -> list[tuple[str, int]]:
        return sorted(
            counts.items(),
            key=lambda kv: (_STAGE_ORDER.get(kv[0], len(STAGES)), kv[0]),
        )

    def render(self, title: str | None = None) -> str:
        """The funnel top to bottom, with survival vs the previous spine step."""
        lines = [f"=== funnel: {title or self.name} ==="]
        prev_spine = None
        for stage, n in self._ordered(self.counts):
            mark = " " if stage in SPINE else "-"
            pct = ""
            if stage in SPINE and prev_spine:
                pct = f"  ({100.0 * n / prev_spine:5.1f}% of {prev_spine:,})"
            elif stage not in SPINE and prev_spine:
                pct = f"  ({100.0 * n / prev_spine:5.1f}% lost here)"
            lines.append(f" {mark} {stage:<24} {n:>12,}{pct}")
            if stage in SPINE:
                prev_spine = n or prev_spine
        return "\n".join(lines)

    def yield_table(self, keep_stage: str = "kept",
                    cost_stage: str = "candidates") -> str:
        """Per-source yield: how much each source paid into the final slice."""
        rows = []
        for src in sorted(self.sources):
            c = self.sources[src]
            m = self.meta.get(src, {})
            kept = c.get(keep_stage, 0)
            cand = c.get(cost_stage, 0)
            games = c.get("games_parsed", 0) or c.get("videos_seen", 0)
            rows.append((src, m.get("kind", ""), games, cand, kept,
                         (100.0 * kept / cand) if cand else 0.0,
                         m.get("mb", 0.0)))
        total_kept = sum(r[4] for r in rows) or 1
        out = [
            "| source | kind | games/videos | candidates | kept | keep rate | share | MB |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for src, kind, games, cand, kept, rate, mb in sorted(
                rows, key=lambda r: -r[4]):
            out.append(
                f"| `{src}` | {kind} | {games:,} | {cand:,} | {kept:,} | "
                f"{rate:.1f}% | {100.0 * kept / total_kept:.1f}% | {mb:,.0f} |"
            )
        return "\n".join(out)

    def markdown(self, title: str | None = None) -> str:
        lines = [f"### Funnel -- {title or self.name}", "",
                 "| stage | count | survival |", "|---|---:|---:|"]
        prev_spine = None
        for stage, n in self._ordered(self.counts):
            pct = ""
            if prev_spine:
                pct = (f"{100.0 * n / prev_spine:.1f}%" if stage in SPINE
                       else f"-{100.0 * n / prev_spine:.1f}%")
            bold = "**" if stage in SPINE else ""
            lines.append(f"| {bold}{stage}{bold} | {n:,} | {pct} |")
            if stage in SPINE:
                prev_spine = n or prev_spine
        return "\n".join(lines)
