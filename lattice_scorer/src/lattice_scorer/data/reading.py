"""Swappable reading-annotation hook (spec section 3).

M001 uses the dataset's own katakana reading. A MeCab or Sudachi annotator
can later implement ``ReadingAnnotator`` without changing callers.
"""

from __future__ import annotations

from typing import Protocol

from lattice_scorer.data.stream import Row


class ReadingAnnotator(Protocol):
    """Produce the reading used for lattice construction from a row."""

    def annotate(self, row: Row) -> str: ...


class DatasetReading:
    """Default annotator: the dataset's ``input`` reading, unchanged."""

    def annotate(self, row: Row) -> str:
        return row.input
