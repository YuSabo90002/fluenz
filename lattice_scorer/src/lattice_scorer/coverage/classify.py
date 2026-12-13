"""Per-row drop-reason classification for coverage reports.

Pipeline per row (spec §12 M1): reading via the annotation hook -> one
normalizer (the same one applied to Mozc keys at load) -> filters -> lattice
-> gold-path DAG.

Drop reasons (SYNTHESIS "Drop-reason taxonomy for coverage reports"), checked
in this fixed order, first match wins:

1. ``length_filter``: normalized reading length (Unicode code points, ー
   counted individually) outside ``[min_len, max_len]`` (default 2..60).
2. ``reading_has_kanji``: the normalized reading contains a CJK ideograph.
3. ``number_read_as_kana``: the output has more ASCII/full-width digits than
   the reading.
4. ``latin_read_as_kana``: the output has more ASCII/full-width Latin letters
   than the reading.
5. ``oov_or_reading_error``: no gold path in the lattice.
6. ``normalization_problem``: the rule table failed on the row (normalization
   raised or broke the ``NormalizedReading`` invariants). No other check can
   be evaluated on such a row, so it is counted here directly.

A row matching none of them is covered.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from lattice_scorer.data.reading import DatasetReading, ReadingAnnotator
from lattice_scorer.data.stream import Row
from lattice_scorer.dict.loader import DictEntry
from lattice_scorer.lattice.build import LatticeConfig, build_lattice
from lattice_scorer.lattice.gold import gold_paths
from lattice_scorer.normalize import NormalizedReading

REASONS: tuple[str, ...] = (
    "length_filter",
    "reading_has_kanji",
    "number_read_as_kana",
    "latin_read_as_kana",
    "oov_or_reading_error",
    "normalization_problem",
)
COVERED = "covered"

DEFAULT_MIN_LEN = 2
DEFAULT_MAX_LEN = 60

# CJK ideographs: Unicode Ideographic characters (〆 〇 Hangzhou numerals,
# CJK unified/compatibility ideographs in the BMP and supplementary planes)
# plus the iteration marks 々 and 〻, which only occur next to kanji.
_IDEOGRAPH_RANGES: tuple[tuple[int, int], ...] = (
    (0x3005, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303B),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2FFFF),
    (0x30000, 0x3FFFF),
)


class _Normalizer(Protocol):
    def normalize(self, original: str) -> NormalizedReading: ...


@dataclass(frozen=True)
class Filters:
    """Length bounds (inclusive) on the normalized reading."""

    min_len: int = DEFAULT_MIN_LEN
    max_len: int = DEFAULT_MAX_LEN


def is_ideograph(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _IDEOGRAPH_RANGES)


def count_digits(text: str) -> int:
    """ASCII 0-9 and full-width ０-９."""
    return sum(1 for c in text if "0" <= c <= "9" or "０" <= c <= "９")


def count_latin(text: str) -> int:
    """ASCII and full-width Latin letters."""
    return sum(
        1 for c in text if "A" <= c <= "Z" or "a" <= c <= "z" or "Ａ" <= c <= "Ｚ" or "ａ" <= c <= "ｚ"
    )


def _valid_reading(reading: object, original: str) -> bool:
    if not isinstance(reading, NormalizedReading) or not isinstance(reading.text, str):
        return False
    offsets = reading.offsets
    if len(offsets) != len(reading.text) + 1:
        return False
    if offsets[0] != 0 or offsets[-1] != len(original):
        return False
    return all(a <= b for a, b in zip(offsets, offsets[1:]))


def classify_row(
    row: Row,
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    lattice_config: LatticeConfig,
    filters: Filters = Filters(),
    annotator: ReadingAnnotator | None = None,
) -> str:
    """Return ``COVERED`` or the first matching drop reason for ``row``."""
    original = (annotator or DatasetReading()).annotate(row)
    try:
        reading = normalizer.normalize(original)
    except Exception:
        return "normalization_problem"
    if not _valid_reading(reading, original):
        return "normalization_problem"

    text = reading.text
    if not filters.min_len <= len(text) <= filters.max_len:
        return "length_filter"
    if any(is_ideograph(c) for c in text):
        return "reading_has_kanji"
    if count_digits(row.output) > count_digits(original):
        return "number_read_as_kana"
    if count_latin(row.output) > count_latin(original):
        return "latin_read_as_kana"
    lattice = build_lattice(reading, original, entries, lattice_config)
    if gold_paths(lattice, row.output) is None:
        return "oov_or_reading_error"
    return COVERED
