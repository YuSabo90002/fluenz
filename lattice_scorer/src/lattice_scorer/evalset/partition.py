"""Content-hash split of dataset rows into eval and train (INTENT SC3, E11).

The dataset has no stable row ids and no held-out split, so rows are split by
the content they carry: the normalized reading and the ``output``. Identical
content always gets the same hash and therefore the same partition, whatever
its position in the stream. The hash, modulus, and rule are frozen from M002
on (INTENT Constraints); ``is_train_row`` is the training-side filter.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

from lattice_scorer.data.stream import Row
from lattice_scorer.normalize import NormalizedReading

EVAL_MODULUS: int = 32
EVAL: str = "eval"
TRAIN: str = "train"


class _Normalizer(Protocol):
    def normalize(self, original: str) -> NormalizedReading: ...


def content_hash(normalized_reading: str, output: str) -> str:
    """Lowercase hex sha256 of ``normalized_reading + "\\x00" + output`` in UTF-8."""
    return hashlib.sha256((normalized_reading + "\x00" + output).encode("utf-8")).hexdigest()


def partition_of(content_hash: str) -> str:
    """``"eval"`` when the first 8 hex digits are divisible by ``EVAL_MODULUS``, else ``"train"``."""
    return EVAL if int(content_hash[:8], 16) % EVAL_MODULUS == 0 else TRAIN


def row_hash(row: Row, normalizer: _Normalizer) -> str | None:
    """``content_hash`` of a row, or None when normalizing its ``input`` raises."""
    try:
        reading = normalizer.normalize(row.input)
    except Exception:
        return None
    return content_hash(reading.text, row.output)


def is_train_row(row: Row, normalizer: _Normalizer) -> bool:
    """True when the row belongs to the train partition; False when normalization raises."""
    h = row_hash(row, normalizer)
    return h is not None and partition_of(h) == TRAIN
