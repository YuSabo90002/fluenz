"""Stream zenz-v2.5-dataset subsets at a pinned revision, one file at a time.

The Hugging Face ``default`` config merges both JSONL files without a source
column, so each file is loaded separately and its file name becomes the
row's ``source`` label. Loading always uses ``streaming=True``; nothing is
bulk-downloaded.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

DATASET_ID: str = "Miwa-Keita/zenz-v2.5-dataset"
DATASET_REVISION: str = "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"
SUBSETS: tuple[str, str] = ("train_wikipedia.jsonl", "train_llm-jp-corpus-v3.jsonl")


@dataclass(frozen=True)
class Row:
    """One dataset row labelled with the subset file it came from."""

    source: str
    input: str
    output: str
    left_context: str | None


def subset_url(subset: str, revision: str = DATASET_REVISION) -> str:
    """Return the revision-pinned ``hf://`` path of one subset file."""
    return f"hf://datasets/{DATASET_ID}@{revision}/{subset}"


def stream_subset(subset: str, revision: str = DATASET_REVISION) -> Iterator[Row]:
    """Yield the rows of one subset file in file order, streaming only."""
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}; expected one of {SUBSETS}")

    import datasets

    features = datasets.Features(
        {
            "input": datasets.Value("string"),
            "output": datasets.Value("string"),
            "left_context": datasets.Value("string"),
        }
    )
    dataset = datasets.load_dataset(
        "json",
        data_files=subset_url(subset, revision),
        split="train",
        streaming=True,
        features=features,
    )
    for record in dataset:
        yield Row(
            source=subset,
            input=record["input"],
            output=record["output"],
            left_context=record["left_context"],
        )
