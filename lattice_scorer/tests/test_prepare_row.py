"""prepare_row: reasons equal classify_row for every reason, and the artifacts match the contract.

Offline: small fixture dictionaries and synthetic rows; no network, no Mozc.
"""

from __future__ import annotations

import pytest

from lattice_scorer.coverage.classify import COVERED, REASONS, Filters, PreparedRow, classify_row, prepare_row
from lattice_scorer.data.stream import Row
from lattice_scorer.dict.loader import DictEntry
from lattice_scorer.lattice import LatticeConfig
from lattice_scorer.lattice.gold import GoldDag
from lattice_scorer.lattice.node import Lattice
from lattice_scorer.normalize import NormalizedReading, load_normalizer

NORMALIZER = load_normalizer()
CONFIG = LatticeConfig(unk_pos_id=1851)
WIKI = "train_wikipedia.jsonl"


def _entries(*items: tuple[str, str]) -> dict[str, list[DictEntry]]:
    out: dict[str, list[DictEntry]] = {}
    for key, surface in items:
        k = NORMALIZER.normalize_key(key)
        out.setdefault(k, []).append(DictEntry(k, 10, 10, 1000, surface))
    return out


ENTRIES = _entries(("きしゃ", "記者"), ("き", "記"), ("しゃ", "者"), ("とうきょう", "東京"))


class _RaisingNormalizer:
    def normalize(self, original: str) -> NormalizedReading:
        raise ValueError("rule table failure")


class _BrokenOffsetsNormalizer:
    def normalize(self, original: str) -> NormalizedReading:
        return NormalizedReading("あ", (0, 0))


class _Upper:
    """Annotator that ignores the dataset reading."""

    def annotate(self, row: Row) -> str:
        return "キシャ"


def _row(reading: str, output: str) -> Row:
    return Row(WIKI, reading, output, None)


# (row, normalizer, expected reason) covering every reason plus COVERED.
CASES = [
    (_row("キシャ", "記者"), NORMALIZER, COVERED),
    (_row("ナニモ", "なにも"), NORMALIZER, COVERED),
    (_row("ア", "亜"), NORMALIZER, "length_filter"),
    (_row("ア" * 61, "亜"), NORMALIZER, "length_filter"),
    (_row("漢字", "漢字"), NORMALIZER, "reading_has_kanji"),
    (_row("ニセン", "2000"), NORMALIZER, "number_read_as_kana"),
    (_row("エー", "A"), NORMALIZER, "latin_read_as_kana"),
    (_row("キシャ", "汽車"), NORMALIZER, "oov_or_reading_error"),
    (_row("キシャ", "記者"), _RaisingNormalizer(), "normalization_problem"),
    (_row("キシャ", "記者"), _BrokenOffsetsNormalizer(), "normalization_problem"),
]


def test_cases_cover_every_reason() -> None:
    assert {reason for _, _, reason in CASES} == {COVERED, *REASONS}


@pytest.mark.parametrize(("row", "normalizer", "reason"), CASES)
def test_prepare_row_reason_equals_classify_row(row: Row, normalizer, reason: str) -> None:
    prepared = prepare_row(row, normalizer, ENTRIES, CONFIG)
    assert isinstance(prepared, PreparedRow)
    assert prepared.reason == reason
    assert classify_row(row, normalizer, ENTRIES, CONFIG) == reason


@pytest.mark.parametrize(("row", "normalizer", "reason"), CASES)
def test_prepare_row_artifacts(row: Row, normalizer, reason: str) -> None:
    prepared = prepare_row(row, normalizer, ENTRIES, CONFIG)
    assert prepared.original == row.input
    assert (prepared.reading is None) == (reason == "normalization_problem")
    assert (prepared.lattice is not None) == (reason in (COVERED, "oov_or_reading_error"))
    assert (prepared.gold is not None) == (reason == COVERED)
    if prepared.reading is not None:
        assert prepared.reading == NORMALIZER.normalize(row.input)
    if prepared.lattice is not None:
        assert isinstance(prepared.lattice, Lattice)
        assert prepared.lattice.reading == prepared.reading.text
    if prepared.gold is not None:
        assert isinstance(prepared.gold, GoldDag)
        assert prepared.gold.state_edges


def test_prepare_row_gold_paths_spell_the_output() -> None:
    prepared = prepare_row(_row("キシャ", "記者"), NORMALIZER, ENTRIES, CONFIG)
    surfaces = {"".join(prepared.lattice.nodes[i].surface for i in path) for path in prepared.gold.paths()}
    assert surfaces == {"記者"}


def test_prepare_row_filters_and_annotator_pass_through() -> None:
    row = _row("ナニモ", "記者")
    assert prepare_row(row, NORMALIZER, ENTRIES, CONFIG, Filters(4, 60)).reason == "length_filter"
    assert classify_row(row, NORMALIZER, ENTRIES, CONFIG, Filters(4, 60)) == "length_filter"
    prepared = prepare_row(row, NORMALIZER, ENTRIES, CONFIG, annotator=_Upper())
    assert prepared.original == "キシャ" and prepared.reason == COVERED
    assert classify_row(row, NORMALIZER, ENTRIES, CONFIG, annotator=_Upper()) == COVERED
