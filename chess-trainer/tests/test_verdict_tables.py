"""Verdict tables must attribute every number to the arm above it.

Task #480. The commentary-placement campaign's writer emitted rows with one
fewer cell than the header -- it skipped the leading ``parent`` column -- so
every arm's numbers rendered one column to the LEFT of its own header. The
markdown was still a valid table, so nothing failed and nothing looked wrong;
the published verdict simply credited each result to the wrong arm.

Three layers are checked here, because the bug can enter at three points:

1. the shared checker itself actually catches a dropped cell (and does not
   cry wolf on escaped pipes or fenced code);
2. **every** campaign verdict writer publishes through that checker, so a new
   campaign cannot hand-roll an unguarded ``open(VERDICT_PATH, "w")``;
3. the two sibling campaigns whose tables carry a ``parent`` column re-render
   from their persisted results with the parent cell in the parent column.

Layer 2 is the one that generalises: it is a property of the whole package,
not of the campaigns that happened to be audited.
"""

from __future__ import annotations

import glob
import json
import os
import re

import pytest

from chess_trainer import verdict_tables


# --------------------------------------------------------------------------- #
# 1. the checker
# --------------------------------------------------------------------------- #
GOOD = (
    "| metric | parent | armA | armB |\n"
    "|---|---:|---:|---:|\n"
    "| match | 50% | 60% | 70% |\n"
)
# The bug: the row forgot the parent cell, so 60% sits under `parent`, 70%
# under `armA`, and armB reads as missing.
SHIFTED = (
    "| metric | parent | armA | armB |\n"
    "|---|---:|---:|---:|\n"
    "| match | 60% | 70% |\n"
)


def test_aligned_table_passes():
    assert verdict_tables.misaligned_rows(GOOD) == []
    assert verdict_tables.check(GOOD) == GOOD


def test_a_row_that_skips_the_parent_cell_is_caught():
    bad = verdict_tables.misaligned_rows(SHIFTED)
    assert len(bad) == 1
    line_no, cells, header_cells, _ = bad[0]
    assert (line_no, cells, header_cells) == (3, 3, 4)
    with pytest.raises(verdict_tables.VerdictTableError, match="parent"):
        verdict_tables.check(SHIFTED, "X.md")


def test_a_row_with_an_extra_cell_is_caught_too():
    text = GOOD + "| match | 50% | 60% | 70% | 80% |\n"
    assert len(verdict_tables.misaligned_rows(text)) == 1


def test_separate_tables_are_measured_against_their_own_headers():
    text = GOOD + "\nsome prose\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    assert verdict_tables.misaligned_rows(text) == []


def test_escaped_pipes_are_cell_content_not_separators():
    """`commscale5 \\| eg30` is one cell; a naive split reads it as two."""
    text = (
        "| pair | match |\n"
        "|---|---:|\n"
        "| commscale5 \\| eg30 | 0.298 |\n"
    )
    assert verdict_tables.misaligned_rows(text) == []


def test_fenced_code_blocks_are_not_tables():
    text = "```\n| not | a | table |\n| x |\n```\n"
    assert verdict_tables.misaligned_rows(text) == []


# --------------------------------------------------------------------------- #
# 2. write / append refuse to publish a shifted table
# --------------------------------------------------------------------------- #
def test_write_publishes_an_aligned_verdict(tmp_path):
    p = tmp_path / "nested" / "V.md"
    verdict_tables.write(str(p), GOOD)
    assert p.read_text() == GOOD


def test_write_refuses_and_keeps_the_previous_verdict(tmp_path):
    """A buggy re-render must not replace a correct published verdict."""
    p = tmp_path / "V.md"
    verdict_tables.write(str(p), GOOD)
    with pytest.raises(verdict_tables.VerdictTableError):
        verdict_tables.write(str(p), SHIFTED)
    assert p.read_text() == GOOD                      # untouched
    assert (tmp_path / "V.md.misaligned").read_text() == SHIFTED   # evidence kept


def test_append_validates_the_resulting_document(tmp_path):
    p = tmp_path / "V.md"
    verdict_tables.write(str(p), GOOD)
    verdict_tables.append(str(p), "\n## Escalation\n\n" + GOOD)
    assert p.read_text().count("| match | 50% | 60% | 70% |") == 2
    with pytest.raises(verdict_tables.VerdictTableError):
        verdict_tables.append(str(p), "\n" + SHIFTED)


# --------------------------------------------------------------------------- #
# 3. EVERY campaign verdict writer goes through the guard
# --------------------------------------------------------------------------- #
PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "chess_trainer")
_UNGUARDED = re.compile(
    r'open\(\s*VERDICT_PATH\s*,\s*["\'][wa]'          # write/append in place
    r'|os\.replace\([^)]*,\s*VERDICT_PATH\s*\)'       # atomic-rename hand-roll
    r'|shutil\.(?:copy|move)\([^)]*,\s*VERDICT_PATH\s*\)')


def _verdict_modules() -> list[str]:
    out = []
    for path in sorted(glob.glob(os.path.join(PKG, "*.py"))):
        with open(path) as f:
            src = f.read()
        if re.search(r'^VERDICT_PATH\s*=', src, re.M):
            out.append(path)
    return out


def test_there_are_campaign_verdict_writers_to_check():
    assert len(_verdict_modules()) >= 20


@pytest.mark.parametrize("path", _verdict_modules(),
                         ids=lambda p: os.path.basename(p))
def test_no_campaign_writes_its_verdict_unguarded(path):
    """A new campaign must publish via ``verdict_tables``, not raw ``open``.

    This is the assertion that generalises: without it the next campaign can
    reintroduce the column shift, and no amount of auditing the old ones
    helps.
    """
    with open(path) as f:
        src = f.read()
    name = os.path.basename(path)
    assert not _UNGUARDED.search(src), (
        f"{name} writes VERDICT_PATH directly; use "
        "verdict_tables.write()/append() so the row widths are checked.")
    assert re.search(r"verdict_tables\.(write|append)\(", src), (
        f"{name} defines VERDICT_PATH but never publishes through "
        "verdict_tables -- its verdict is unguarded.")
    assert re.search(r"^from chess_trainer import .*\bverdict_tables\b", src,
                     re.M), f"{name} uses verdict_tables without importing it"


# --------------------------------------------------------------------------- #
# 4. the published verdicts, and the sibling writers that made them
# --------------------------------------------------------------------------- #
DOCS = os.path.join(os.path.dirname(PKG), "docs")


@pytest.mark.parametrize(
    "path", sorted(glob.glob(os.path.join(DOCS, "**", "*.md"), recursive=True)),
    ids=lambda p: os.path.basename(p))
def test_committed_docs_have_aligned_tables(path):
    with open(path) as f:
        bad = verdict_tables.misaligned_rows(f.read())
    assert not bad, f"{os.path.basename(path)} has misaligned rows: {bad[:5]}"


def _results(name: str) -> dict:
    with open(os.path.join(DOCS, "research", name)) as f:
        return json.load(f)


def _cells(row: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", row.strip())[1:-1]]


def _parent_table(text: str) -> list[list[str]]:
    """The rows of the one table whose header carries a `parent` column.

    Several tables in these verdicts start with ``| metric |``; only the CoT
    interface table has the parent column the shift bug drops, so it has to be
    located by its header rather than by the first ``| metric |`` line.
    """
    rows, taking = [], False
    for line in text.splitlines():
        cells = _cells(line) if line.strip().startswith("|") else None
        if cells is None:
            if taking:
                break
            continue
        if not taking:
            taking = len(cells) > 1 and cells[1] == "parent"
            if taking:
                rows.append(cells)
            continue
        rows.append(cells)
    assert taking, "no table with a `parent` column found"
    return rows


def _find(rows: list[list[str]], label: str) -> list[str]:
    return next(r for r in rows if r[0] == label)


def _rerender(mod, args, tmp_path, monkeypatch) -> str:
    out = tmp_path / "verdict.md"
    monkeypatch.setattr(mod, "VERDICT_PATH", str(out))
    mod._write_verdict(*args)
    return out.read_text()


def _cotdose(tmp_path, monkeypatch) -> tuple[str, dict]:
    from chess_trainer import cotdose_run as c
    r = _results("cotdose_results.json")
    text = _rerender(c, (r["corpus_report"], r["arms"], r["parent_cot_interface"],
                         r["token_accounting"], r["recommended_arm"],
                         r["decision_notes"]), tmp_path, monkeypatch)
    return text, r


def _commrep(tmp_path, monkeypatch) -> tuple[str, dict]:
    from chess_trainer import commrep_run as c
    r = _results("commrep_results.json")
    text = _rerender(c, (r["corpus_report"], r["arms"], r["parent_cot_interface"],
                         r["winning_fill_strategy"], r["decision_notes"]),
                     tmp_path, monkeypatch)
    return text, r


@pytest.mark.parametrize("render", [_cotdose, _commrep],
                         ids=["cotdose", "commrep"])
def test_sibling_verdict_rerenders_aligned(render, tmp_path, monkeypatch):
    """Re-rendered from the persisted results, every row lines up."""
    text, _ = render(tmp_path, monkeypatch)
    assert verdict_tables.misaligned_rows(text) == []


@pytest.mark.parametrize("render", [_cotdose, _commrep],
                         ids=["cotdose", "commrep"])
def test_sibling_parent_column_carries_the_parent(render, tmp_path,
                                                  monkeypatch):
    """The `parent` column must hold the parent's number, not arm one's.

    A dropped parent cell keeps the row *looking* fine while shifting the arms
    left, so width alone is not enough -- the value has to be checked.
    """
    text, r = render(tmp_path, monkeypatch)
    rows = _parent_table(text)
    header = rows[0]
    assert header[1] == "parent", header
    arms = header[2:]
    assert set(arms) == set(r["arms"]), arms

    pv = r["parent_cot_interface"]["greedy_legal_rate"]
    row = _find(rows, "greedy legal rate")
    assert len(row) == len(header), "row width does not match the header"
    assert row[1] == f"{pv:.0%}", f"parent cell {row[1]!r} != parent {pv:.0%}"
    for i, arm in enumerate(arms):
        av = r["arms"][arm]["cot_interface"]["greedy_legal_rate"]
        assert row[2 + i] == f"{av:.0%}", (
            f"{arm} should read {av:.0%}, table says {row[2 + i]!r} -- the "
            "columns are shifted")
