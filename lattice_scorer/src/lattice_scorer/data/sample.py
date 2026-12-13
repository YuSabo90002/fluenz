"""Deterministic seeded sampling over an ordered row iterator.

The dataset files are ordered, so taking the head biases coverage. Two
methods are offered, and callers record which one they used:

- ``buffered_shuffle``: a reservoir of ``buffer_size`` rows; each incoming
  row replaces a randomly chosen buffered row, which is emitted. When the
  input ends, the remaining buffer is emitted in shuffled order.
- ``stride``: every ``stride``-th row, starting at offset ``seed % stride``.

Both read the input lazily and stop as soon as ``n`` rows are selected.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator

from lattice_scorer.data.stream import Row

METHODS: tuple[str, str] = ("buffered_shuffle", "stride")


def _buffered_shuffle(rows: Iterable[Row], rng: random.Random, buffer_size: int) -> Iterator[Row]:
    buffer: list[Row] = []
    for row in rows:
        if len(buffer) < buffer_size:
            buffer.append(row)
            continue
        index = rng.randrange(buffer_size)
        yield buffer[index]
        buffer[index] = row
    rng.shuffle(buffer)
    yield from buffer


def _stride(rows: Iterable[Row], offset: int, stride: int) -> Iterator[Row]:
    for position, row in enumerate(rows):
        if position % stride == offset:
            yield row


def sample_rows(
    rows: Iterable[Row],
    n: int,
    seed: int,
    method: str,
    buffer_size: int = 10000,
    stride: int = 1,
) -> list[Row]:
    """Select up to ``n`` rows deterministically for the given arguments.

    Returns fewer than ``n`` rows when the input is shorter; an empty input
    or ``n == 0`` returns an empty list.
    """
    if method not in METHODS:
        raise ValueError(f"unknown sampling method {method!r}; expected one of {METHODS}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return []
    if method == "buffered_shuffle":
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be positive, got {buffer_size}")
        selected = _buffered_shuffle(rows, random.Random(seed), buffer_size)
    else:
        if stride < 1:
            raise ValueError(f"stride must be positive, got {stride}")
        selected = _stride(rows, seed % stride, stride)

    result: list[Row] = []
    for row in selected:
        result.append(row)
        if len(result) == n:
            break
    return result
