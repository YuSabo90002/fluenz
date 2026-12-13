"""Training-sample augmentation (spec §6.3-§6.4; INTENT E2, E3).

Each selected row is transformed in place by up to three augmentations,
applied in the order ``partial``, ``head_to_context``, ``empty_context``.
Whether each one applies is an independent draw from
``derived_rng(seed, kind, subset, row_index)``, so the result does not depend
on processing order; the same RNG then chooses the cut.

Cuts reuse the M002 eval-set rule (``evalset.build.choose_cut``): the best
gold path under neural-free scores with beta = alpha = 1.0, a seeded choice
among its inner node boundaries ``(reading_pos, output_pos)``, where
``output_pos`` comes from the gold ``state_edges``. ``reading_pos`` maps to
the original input through the normalized reading's offsets.

- partial: input = original prefix up to the cut, output = ``output[:output_pos]``.
- head_to_context: left context = context + ``output[:output_pos]``, input =
  original suffix from the cut, output = ``output[output_pos:]``.
- empty_context: left context = ``""``.

A transformed input is re-normalized and must equal the matching slice of
the current reading; its lattice and gold DAG are rebuilt (the length filter
is not reapplied). A sample whose best gold path has no inner boundary keeps
its form and counts as ``no_inner_boundary``; one whose transformed form
fails these checks keeps its form and counts as ``cut_rejected``. A
``partial`` then ``head_to_context`` sample takes its second cut on the
partial sample's rebuilt lattice. Finally the left context is truncated to
its last ``ctx_max_len`` characters (``None`` or empty stays ``""``).
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from lattice_scorer.dict.loader import ConnectionMatrix, DictEntry
from lattice_scorer.evalset.build import choose_cut, derived_rng
from lattice_scorer.lattice.build import LatticeConfig, build_lattice
from lattice_scorer.lattice.gold import GoldDag, gold_paths
from lattice_scorer.lattice.node import Lattice
from lattice_scorer.normalize import NormalizedReading
from lattice_scorer.trainset.config import AUGMENT_KINDS

PARTIAL, HEAD_TO_CONTEXT, EMPTY_CONTEXT = AUGMENT_KINDS
#: Per-row augmentation counters, in ``meta.json`` ``per_subset`` order.
COUNTER_KEYS: tuple[str, ...] = (*AUGMENT_KINDS, "no_inner_boundary", "cut_rejected")


class _Normalizer(Protocol):
    def normalize(self, original: str) -> NormalizedReading: ...


@dataclass(frozen=True)
class Working:
    """A sample under construction: original input text, its reading, output, context, lattice, gold."""

    original: str
    reading: NormalizedReading
    output: str
    context: str
    lattice: Lattice
    gold: GoldDag


@dataclass(frozen=True)
class Augmented:
    sample: Working
    augment: tuple[str, ...]
    counts: dict[str, int]


def truncate_context(context: str | None, ctx_max_len: int) -> str:
    """The last ``ctx_max_len`` characters of ``context``; ``None`` or empty gives ``""``."""
    if not context or ctx_max_len <= 0:
        return ""
    return context[-ctx_max_len:]


def _rebuild(
    original: str,
    expected: str,
    output: str,
    context: str,
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    lattice_config: LatticeConfig,
) -> Working | None:
    try:
        reading = normalizer.normalize(original)
    except Exception:
        return None
    if reading.text != expected:
        return None
    try:
        lattice = build_lattice(reading, original, entries, lattice_config)
    except ValueError:
        return None
    gold = gold_paths(lattice, output)
    if gold is None:
        return None
    return Working(original, reading, output, context, lattice, gold)


def cut_partial(
    w: Working,
    cut: tuple[int, int],
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    lattice_config: LatticeConfig,
) -> Working | None:
    """Input = original prefix up to the cut, output = ``output[:output_pos]``; None when the checks fail."""
    r, o = cut
    original = w.original[: w.reading.offsets[r]]
    return _rebuild(original, w.reading.text[:r], w.output[:o], w.context, normalizer, entries, lattice_config)


def shift_head(
    w: Working,
    cut: tuple[int, int],
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    lattice_config: LatticeConfig,
) -> Working | None:
    """Move ``output[:output_pos]`` to the left context; input = original suffix; None when the checks fail."""
    r, o = cut
    original = w.original[w.reading.offsets[r] :]
    return _rebuild(
        original, w.reading.text[r:], w.output[o:], w.context + w.output[:o], normalizer, entries, lattice_config
    )


def augment_row(
    start: Working,
    *,
    seed: int,
    subset: str,
    row_index: int,
    fractions: Mapping[str, float],
    ctx_max_len: int,
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    connection: ConnectionMatrix,
    lattice_config: LatticeConfig,
) -> Augmented:
    """Apply the drawn augmentations to one selected row; see the module docstring."""
    counts = {key: 0 for key in COUNTER_KEYS}
    applied: list[str] = []
    w = start
    for kind, transform in ((PARTIAL, cut_partial), (HEAD_TO_CONTEXT, shift_head)):
        rng: random.Random = derived_rng(seed, kind, subset, row_index)
        if not rng.random() < fractions[kind]:
            continue
        cut = choose_cut(w.lattice, w.gold, connection, rng)
        if cut is None:
            counts["no_inner_boundary"] += 1
            continue
        new = transform(w, cut, normalizer, entries, lattice_config)
        if new is None:
            counts["cut_rejected"] += 1
            continue
        w = new
        applied.append(kind)
        counts[kind] += 1
    if derived_rng(seed, EMPTY_CONTEXT, subset, row_index).random() < fractions[EMPTY_CONTEXT]:
        w = Working(w.original, w.reading, w.output, "", w.lattice, w.gold)
        applied.append(EMPTY_CONTEXT)
        counts[EMPTY_CONTEXT] += 1
    w = Working(w.original, w.reading, w.output, truncate_context(w.context, ctx_max_len), w.lattice, w.gold)
    return Augmented(w, tuple(applied), counts)
