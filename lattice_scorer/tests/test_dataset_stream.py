"""Network test: stream a few rows of each subset at the pinned revision."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS, Row, stream_subset, subset_url

ROWS_PER_SUBSET = 5
MAX_CACHE_BYTES = 100 * 1024 * 1024


def _tree_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def test_subset_url_pins_revision() -> None:
    assert DATASET_REVISION == "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"
    assert subset_url(SUBSETS[0]) == (
        "hf://datasets/Miwa-Keita/zenz-v2.5-dataset@"
        "7d9c9ea36347b638a627c1d264da48ebc7eb38aa/train_wikipedia.jsonl"
    )


def test_unknown_subset_rejected() -> None:
    with pytest.raises(ValueError):
        next(stream_subset("train_unknown.jsonl"))


@pytest.mark.network
def test_streams_both_subsets_with_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(cache))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache / "datasets"))
    import datasets.config

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", cache / "datasets")

    assert SUBSETS == ("train_wikipedia.jsonl", "train_llm-jp-corpus-v3.jsonl")
    for subset in SUBSETS:
        rows = list(itertools.islice(stream_subset(subset, DATASET_REVISION), ROWS_PER_SUBSET))
        assert len(rows) == ROWS_PER_SUBSET, subset
        for row in rows:
            assert isinstance(row, Row)
            assert row.source == subset
            assert isinstance(row.input, str)
            assert isinstance(row.output, str)
            assert row.left_context is None or isinstance(row.left_context, str)

    assert _tree_bytes(tmp_path) < MAX_CACHE_BYTES
