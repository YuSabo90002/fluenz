"""Gold-path coverage report with ordered drop-reason classification (spec §12 M1)."""

from lattice_scorer.coverage.classify import COVERED, REASONS, Filters, classify_row
from lattice_scorer.coverage.report import (
    METADATA_KEYS,
    TABLE_HEADER,
    SubsetCounts,
    build_report,
    count_subset,
    render_json,
    render_markdown,
)

__all__ = [
    "COVERED",
    "METADATA_KEYS",
    "REASONS",
    "TABLE_HEADER",
    "Filters",
    "SubsetCounts",
    "build_report",
    "classify_row",
    "count_subset",
    "render_json",
    "render_markdown",
]
