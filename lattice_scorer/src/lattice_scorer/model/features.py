"""Featurization: ``ModelItem`` samples to a ``ModelBatch`` of CPU tensors (spec §7.1-§7.3).

Tokens per item are ``vocab.encode(left_context[-ctx_max_len:]) + [SEP] +
vocab.encode(reading)`` (``[SEP] + reading`` for an empty context, INTENT
E3), right-padded with ``Vocab.PAD``; ``reading_start[b]`` is the token index
of reading position 0 and ``reading_last[b]`` that of the reading's last
character (``reading_start - 1``, the SEP token, for an empty reading). Node ``[s, e)`` of sample ``b`` gathers the hidden
states at ``reading_start[b] + s`` and ``reading_start[b] + e - 1``; BOS/EOS
(``start == end``) have ``is_span`` False and score exactly 0. Node costs
are standardized with ``CostStats``; surfaces become vocabulary ids from
``PackedLattice.surface_codepoints``/``surface_offsets``. The CRF part is
``lattice_scorer.crf.packed.collate``. Everything per node or per edge is
NumPy over concatenated arrays (no per-edge Python loop), so ``build_batch``
can run inside DataLoader workers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch

from lattice_scorer.crf.packed import PackedBatch, PackedLattice, collate
from lattice_scorer.model.vocab import Vocab


@dataclass(frozen=True)
class CostStats:
    """Mozc cost standardization: ``(cost - mean) / std``."""

    mean: float
    std: float

    def standardize(self, cost: np.ndarray) -> np.ndarray:
        return ((np.asarray(cost, dtype=np.float64) - self.mean) / self.std).astype(np.float32)


@dataclass(frozen=True, eq=False)
class ModelItem:
    """One model input; ``reading`` is the normalized reading the lattice's ``start``/``end`` index."""

    left_context: str
    reading: str
    packed: PackedLattice


@dataclass(frozen=True, eq=False)
class ModelBatch:
    """``build_batch`` output. ``N`` = ``packed.num_nodes`` (global packed order)."""

    tokens: torch.Tensor  # int64 [B, T]
    token_mask: torch.Tensor  # bool [B, T], True = real token
    reading_start: torch.Tensor  # int64 [B]
    reading_last: torch.Tensor  # int64 [B], reading_start + reading_length - 1 (SEP for an empty reading)
    span_start: torch.Tensor  # int64 [N], token index of h_s (0 for BOS/EOS)
    span_end: torch.Tensor  # int64 [N], token index of h_{e-1} (0 for BOS/EOS)
    is_span: torch.Tensor  # bool [N], False for BOS/EOS
    surface_ids: torch.Tensor  # int64 [N, S], PAD-padded
    surface_mask: torch.Tensor  # bool [N, S]
    node_lid: torch.Tensor  # int64 [N]
    node_rid: torch.Tensor  # int64 [N]
    node_cost: torch.Tensor  # float32 [N], standardized
    node_is_unk: torch.Tensor  # float32 [N]
    packed: PackedBatch

    def to(self, device: torch.device | str) -> ModelBatch:
        kwargs = {}
        for f in fields(self):
            value = getattr(self, f.name)
            kwargs[f.name] = value.to(device)
        return ModelBatch(**kwargs)


def context_tokens(left_context: str, reading: str, vocab: Vocab, ctx_max_len: int) -> list[int]:
    ctx = left_context[-ctx_max_len:] if ctx_max_len > 0 else ""
    return vocab.encode(ctx) + [Vocab.SEP] + vocab.encode(reading)


def build_batch(items: Sequence[ModelItem], vocab: Vocab, cost_stats: CostStats, ctx_max_len: int) -> ModelBatch:
    """CPU ``ModelBatch`` for ``items``; ``ValueError`` when a reading and its lattice disagree in length."""
    items = tuple(items)
    if not items:
        raise ValueError("build_batch needs at least one item")
    if ctx_max_len < 0:
        raise ValueError(f"ctx_max_len must be >= 0, got {ctx_max_len}")
    if not cost_stats.std > 0:
        raise ValueError(f"cost_stats.std must be positive, got {cost_stats.std}")
    batch_size = len(items)

    token_lists = []
    reading_start = np.empty(batch_size, dtype=np.int64)
    reading_last = np.empty(batch_size, dtype=np.int64)
    for b, item in enumerate(items):
        if len(item.reading) != item.packed.reading_length:
            raise ValueError(
                f"item {b}: reading has {len(item.reading)} characters, lattice has reading_length {item.packed.reading_length}"
            )
        toks = context_tokens(item.left_context, item.reading, vocab, ctx_max_len)
        reading_start[b] = len(toks) - len(item.reading)
        reading_last[b] = len(toks) - 1
        token_lists.append(toks)
    width = max(len(t) for t in token_lists)
    tokens = np.full((batch_size, width), Vocab.PAD, dtype=np.int64)
    token_mask = np.zeros((batch_size, width), dtype=bool)
    for b, toks in enumerate(token_lists):
        tokens[b, : len(toks)] = toks
        token_mask[b, : len(toks)] = True

    packed = collate([item.packed for item in items])
    samples = [item.packed for item in items]
    cat = lambda name: np.concatenate([getattr(s, name) for s in samples])  # noqa: E731
    node_sample = packed.node_sample.numpy()
    start = cat("node_start").astype(np.int64)
    end = cat("node_end").astype(np.int64)
    is_span = end > start
    rs = reading_start[node_sample]
    span_start = np.where(is_span, rs + start, 0)
    span_end = np.where(is_span, rs + end - 1, 0)

    # Surfaces: per-sample offsets shifted into the concatenated code points.
    num_nodes = packed.num_nodes
    lengths = np.concatenate([np.diff(s.surface_offsets) for s in samples]).astype(np.int64)
    codepoints = cat("surface_codepoints")
    ids = vocab.encode_codepoints(codepoints)
    s_width = max(1, int(lengths.max()) if num_nodes else 1)
    surface_ids = np.full((num_nodes, s_width), Vocab.PAD, dtype=np.int64)
    surface_mask = np.zeros((num_nodes, s_width), dtype=bool)
    if len(ids):
        row = np.repeat(np.arange(num_nodes, dtype=np.int64), lengths)
        first = np.zeros(num_nodes, dtype=np.int64)
        np.cumsum(lengths[:-1], out=first[1:])
        col = np.arange(len(ids), dtype=np.int64) - np.repeat(first, lengths)
        surface_ids[row, col] = ids
        surface_mask[row, col] = True

    return ModelBatch(
        tokens=torch.from_numpy(tokens),
        token_mask=torch.from_numpy(token_mask),
        reading_start=torch.from_numpy(reading_start),
        reading_last=torch.from_numpy(reading_last),
        span_start=torch.from_numpy(span_start),
        span_end=torch.from_numpy(span_end),
        is_span=torch.from_numpy(is_span),
        surface_ids=torch.from_numpy(surface_ids),
        surface_mask=torch.from_numpy(surface_mask),
        node_lid=torch.from_numpy(cat("node_lid").astype(np.int64)),
        node_rid=torch.from_numpy(cat("node_rid").astype(np.int64)),
        node_cost=torch.from_numpy(cost_stats.standardize(cat("node_cost"))),
        node_is_unk=torch.from_numpy(cat("node_is_unk").astype(np.float32)),
        packed=packed,
    )
