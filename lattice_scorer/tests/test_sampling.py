"""Offline tests for deterministic sampling and the reading hook."""

from __future__ import annotations

import pytest

from lattice_scorer.data.reading import DatasetReading, ReadingAnnotator
from lattice_scorer.data.sample import sample_rows
from lattice_scorer.data.stream import Row


def _rows(count: int) -> list[Row]:
    return [Row("train_wikipedia.jsonl", f"ヨミ{i}", f"表記{i}", None) for i in range(count)]


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [("buffered_shuffle", {"buffer_size": 100}), ("stride", {"stride": 7})],
)
def test_identical_arguments_give_identical_lists(method: str, kwargs: dict[str, int]) -> None:
    first = sample_rows(iter(_rows(1000)), 50, 42, method, **kwargs)
    second = sample_rows(iter(_rows(1000)), 50, 42, method, **kwargs)
    assert first == second
    assert len(first) == 50


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [("buffered_shuffle", {"buffer_size": 100}), ("stride", {"stride": 7})],
)
def test_different_seeds_give_different_selections(method: str, kwargs: dict[str, int]) -> None:
    a = sample_rows(iter(_rows(1000)), 50, 1, method, **kwargs)
    b = sample_rows(iter(_rows(1000)), 50, 2, method, **kwargs)
    assert a != b


def test_buffered_shuffle_is_not_the_head() -> None:
    rows = _rows(1000)
    picked = sample_rows(iter(rows), 50, 0, "buffered_shuffle", buffer_size=200)
    assert picked != rows[:50]
    assert len(set(picked)) == 50
    assert set(picked) <= set(rows)


def test_stride_selects_every_kth_row_from_seeded_offset() -> None:
    rows = _rows(1000)
    picked = sample_rows(iter(rows), 10, 3, "stride", stride=7)
    assert picked == rows[3::7][:10]


@pytest.mark.parametrize("method", ["buffered_shuffle", "stride"])
@pytest.mark.parametrize("n", [0, 1, 10, 999, 1000])
def test_never_more_than_n(method: str, n: int) -> None:
    picked = sample_rows(iter(_rows(1000)), n, 5, method, buffer_size=64, stride=1)
    assert len(picked) <= n
    assert len(picked) == n


@pytest.mark.parametrize("method", ["buffered_shuffle", "stride"])
def test_short_input_returns_all_rows(method: str) -> None:
    rows = _rows(30)
    picked = sample_rows(iter(rows), 100, 9, method, buffer_size=1000, stride=1)
    assert len(picked) == 30
    assert sorted(picked, key=lambda r: r.input) == sorted(rows, key=lambda r: r.input)


@pytest.mark.parametrize("method", ["buffered_shuffle", "stride"])
def test_empty_input_returns_empty_list(method: str) -> None:
    assert sample_rows(iter([]), 10, 0, method) == []


def test_unknown_method_rejected() -> None:
    with pytest.raises(ValueError):
        sample_rows(iter(_rows(10)), 5, 0, "head")


def test_dataset_reading_returns_input() -> None:
    row = Row("train_llm-jp-corpus-v3.jsonl", "キシャ 2ニン", "記者2人", "前の文")
    annotator: ReadingAnnotator = DatasetReading()
    assert annotator.annotate(row) == row.input
