"""
verdict_tables.py -- every campaign verdict's rows must line up with its header
===============================================================================

Task #480. The commentary-placement campaign's verdict writer emitted table
rows with one fewer cell than the header: the leading ``parent`` column was
skipped, so every arm's numbers rendered one column to the LEFT of the arm
they belonged to. Nothing crashed, nothing looked malformed, and the markdown
still rendered as a table -- it simply attributed each result to the wrong
arm, in the durable document later campaigns reason from.

That failure is invisible to the writer's author (the row *looks* right in the
source) and invisible to a reader (the table *looks* right on the page). The
only thing that catches it is counting cells, so counting cells is centralised
here and every campaign publishes through :func:`write`.

Two rules, both checked:

* **Row width.** Inside one contiguous block of ``| ... |`` lines the first
  line is the header; every later line must have exactly as many cells. A
  short row is the shift bug; a long row is its mirror image.
* **Publish only what passes.** The check runs BEFORE the target file is
  touched, so a buggy render can never replace a correct published verdict.
  The rejected render is kept next to the target as ``<path>.misaligned`` so
  the evidence survives the failure and can be diffed by hand.

Escaped pipes (``\\|``) inside a cell are cell *content*, not separators, and
fenced code blocks are skipped -- both would otherwise raise false alarms on
verdicts that quote engine lines or arm names containing a pipe.
"""

from __future__ import annotations

import os
import re

__all__ = [
    "VerdictTableError",
    "misaligned_rows",
    "check",
    "write",
    "append",
]

# A cell separator is a pipe that is not backslash-escaped.
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")
_FENCE = re.compile(r"^\s*(?:```|~~~)")


class VerdictTableError(ValueError):
    """A verdict table's rows do not line up with their header."""


def _is_row(line: str) -> bool:
    s = line.strip()
    return len(s) > 1 and s.startswith("|") and s.endswith("|")


def _cell_count(line: str) -> int:
    """Cells in a ``| a | b |`` row (the empty ends are not cells)."""
    return len(_UNESCAPED_PIPE.split(line.strip())) - 2


def misaligned_rows(text: str) -> list[tuple[int, int, int, str]]:
    """Every row whose cell count differs from its own table's header.

    Returns ``(line_number, cells, header_cells, line)`` tuples -- empty when
    the document is well formed.
    """
    bad: list[tuple[int, int, int, str]] = []
    header: int | None = None
    in_fence = False
    for i, line in enumerate(text.splitlines(), 1):
        if _FENCE.match(line):
            in_fence = not in_fence
            header = None
            continue
        if in_fence or not _is_row(line):
            header = None          # a blank/prose line ends the table
            continue
        n = _cell_count(line)
        if header is None:
            header = n             # first row of this block defines the width
            continue
        if n != header:
            bad.append((i, n, header, line.strip()))
    return bad


def check(text: str, path: str | None = None) -> str:
    """Return ``text`` unchanged, or raise :class:`VerdictTableError`."""
    bad = misaligned_rows(text)
    if not bad:
        return text
    where = f" in {path}" if path else ""
    detail = "\n".join(
        f"  line {i}: {n} cells, header has {h}\n    {s}"
        for i, n, h, s in bad[:10])
    more = "" if len(bad) <= 10 else f"\n  ... and {len(bad) - 10} more"
    raise VerdictTableError(
        f"Verdict table rows do not line up with their header{where}. A row "
        "with one cell too few shifts every following number one column to "
        "the LEFT, so the table attributes results to the wrong arm (the "
        "usual cause is a row that forgets the leading `parent` cell):\n"
        + detail + more)


def write(path: str, text: str) -> str:
    """Publish a verdict document, refusing to publish a misaligned one.

    The check runs first, so a failure leaves any previously published (and
    correct) verdict intact. The rejected render is written to
    ``<path>.misaligned`` instead of being thrown away.
    """
    try:
        check(text, path)
    except VerdictTableError:
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path + ".misaligned", "w") as f:
                f.write(text)
        except OSError:
            pass                    # the raise below is what matters
        raise
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    return text


def append(path: str, text: str) -> str:
    """Append a section, validating the RESULTING document.

    Campaigns that escalate (more games, a second stage) append sections to an
    already-published verdict, so the tables that matter are the ones in the
    final file -- validate that, not the fragment.
    """
    prior = ""
    if os.path.exists(path):
        with open(path) as f:
            prior = f.read()
    return write(path, prior + text)
