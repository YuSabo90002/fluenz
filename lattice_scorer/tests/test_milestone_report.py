"""Structure and consistency checks for the M001 milestone report.

The report (lattice_scorer/reports/M001-coverage.md) copies the coverage
table and metadata list produced by ``python -m lattice_scorer.coverage`` at
configs/coverage.yaml. These tests parse it and check the per-subset sum
invariant, the coverage percentages, and the pinned Mozc commit and dataset
revision. They read only the committed report (no network, no Mozc data).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lattice_scorer.coverage import METADATA_KEYS, REASONS, TABLE_HEADER
from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS
from lattice_scorer.dict.fetch import MOZC_COMMIT

REPORT = Path(__file__).resolve().parent.parent / "reports" / "M001-coverage.md"
SECTIONS = ("結果の要約", "被覆率", "次の判断点")


def _text() -> str:
    assert REPORT.is_file(), f"missing report {REPORT}"
    return REPORT.read_text(encoding="utf-8")


def _sections(text: str) -> dict[str, str]:
    """Body of every level-2 section, keyed by heading text."""
    out: dict[str, str] = {}
    current: str | None = None
    for line in text.splitlines():
        m = re.match(r"^## (.+?)\s*$", line)
        if m:
            current = m.group(1)
            out[current] = ""
        elif current is not None:
            out[current] += line + "\n"
    return out


def _rows(body: str) -> dict[str, list[str]]:
    lines = body.splitlines()
    assert TABLE_HEADER in lines, "coverage table header not found verbatim"
    start = lines.index(TABLE_HEADER) + 2  # skip the separator line
    rows: dict[str, list[str]] = {}
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows[cells[0]] = cells
    return rows


def _metadata(body: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in body.splitlines():
        m = re.match(r"^- (\w+): (.*)$", line)
        if m and m.group(1) in METADATA_KEYS:
            meta[m.group(1)] = m.group(2).strip()
    return meta


def test_sections_present_and_prose_non_empty() -> None:
    sections = _sections(_text())
    for name in SECTIONS:
        assert name in sections, f"missing section ## {name}"
    for name in ("結果の要約", "次の判断点"):
        assert sections[name].strip(), f"section ## {name} is empty"


def test_decision_points_numbered_with_recommendation() -> None:
    body = _sections(_text())["次の判断点"]
    items = re.findall(r"^\d+\. ", body, flags=re.MULTILINE)
    assert items, "no numbered decision points"
    blocks = re.split(r"^\d+\. ", body, flags=re.MULTILINE)[1:]
    for block in blocks:
        assert "推奨" in block, f"decision point without recommendation: {block[:40]!r}"


@pytest.mark.parametrize("subset", SUBSETS)
def test_subset_counts_consistent(subset: str) -> None:
    rows = _rows(_sections(_text())["被覆率"])
    assert list(rows) == list(SUBSETS), "subset rows missing or out of order"
    cells = rows[subset]
    assert len(cells) == 4 + len(REASONS)
    extracted, covered = int(cells[1]), int(cells[2])
    reasons = [int(c) for c in cells[4:]]
    assert extracted >= 2000
    assert covered + sum(reasons) == extracted
    assert cells[3] == f"{100 * covered / extracted:.2f}%"


def test_metadata_pins() -> None:
    meta = _metadata(_sections(_text())["被覆率"])
    assert list(meta) == list(METADATA_KEYS)
    assert meta["mozc_commit"] == MOZC_COMMIT
    assert meta["dataset_revision"] == DATASET_REVISION
