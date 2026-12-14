"""Spec §10.2 input assembly for one lattice (INTENT E3, E4, E5).

``spec_inputs`` builds the NumPy inputs of ``cand_encoder.onnx`` and
``scorer.onnx`` from a left context, a ``Lattice`` and the checkpoint
vocabulary, exactly as ``model.features.context_tokens`` and ``build_batch``
featurize one sample: tokens are ``vocab.encode(left_context[-ctx_max_len:])
+ [SEP] + vocab.encode(reading)`` with characters outside the vocabulary as
UNK (1); ``read_offset`` is the token index of reading position 0; nodes
follow ``Lattice.nodes`` (BOS first, EOS last) with reading-relative
``node_start``/``node_end``; ``node_cost`` is the *raw* Mozc cost (the scorer
standardizes it in-graph, SYNTHESIS Settled "Cost input"); surfaces are
``vocab.encode`` ids, PAD (0) past each length, ``S = max(1, longest
surface)``. A reading longer than ``max_reading_len`` raises ``InputError``
(the rule through M004); with the left context cut to ``ctx_max_len``
characters, ``L <= ctx_max_len + 1 + max_reading_len`` (97), the graph's
position-table range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lattice_scorer.lattice.node import Lattice
from lattice_scorer.model import Vocab
from lattice_scorer.model.features import context_tokens

MAX_CONTEXT_CHARS = 32
MAX_READING_CHARS = 64
MAX_TOKENS = MAX_CONTEXT_CHARS + 1 + MAX_READING_CHARS  # 97

CAND_INPUTS: tuple[str, ...] = ("surface_ids", "surface_len")
CAND_OUTPUT = "cand_vec"
SCORER_INPUTS: tuple[str, ...] = (
    "tokens",
    "read_offset",
    "node_start",
    "node_end",
    "cand_vec",
    "node_lid",
    "node_rid",
    "node_cost",
    "node_unk",
)
SCORER_OUTPUT = "node_score"


class InputError(ValueError):
    """An input outside the exported graphs' range (for example a reading over 64 characters)."""


@dataclass(frozen=True, eq=False)
class SpecInputs:
    tokens: np.ndarray  # int64 [L]
    read_offset: np.ndarray  # int64 0-d
    node_start: np.ndarray  # int64 [N]
    node_end: np.ndarray  # int64 [N]
    node_lid: np.ndarray  # int64 [N]
    node_rid: np.ndarray  # int64 [N]
    node_cost: np.ndarray  # float32 [N], raw Mozc cost
    node_unk: np.ndarray  # float32 [N]
    surface_ids: np.ndarray  # int64 [N, S], PAD 0
    surface_len: np.ndarray  # int64 [N]

    def cand_feed(self) -> dict[str, np.ndarray]:
        return {"surface_ids": self.surface_ids, "surface_len": self.surface_len}

    def scorer_feed(self, cand_vec: np.ndarray) -> dict[str, np.ndarray]:
        values = {
            "tokens": self.tokens,
            "read_offset": self.read_offset,
            "node_start": self.node_start,
            "node_end": self.node_end,
            "cand_vec": np.ascontiguousarray(cand_vec, dtype=np.float32),
            "node_lid": self.node_lid,
            "node_rid": self.node_rid,
            "node_cost": self.node_cost,
            "node_unk": self.node_unk,
        }
        return {name: values[name] for name in SCORER_INPUTS}


def spec_inputs(
    left_context: str,
    lattice: Lattice,
    vocab: Vocab,
    ctx_max_len: int = MAX_CONTEXT_CHARS,
    max_reading_len: int = MAX_READING_CHARS,
) -> SpecInputs:
    """The §10.2 inputs of one lattice; ``InputError`` for a reading over ``max_reading_len`` characters."""
    reading = lattice.reading
    if len(reading) > max_reading_len:
        raise InputError(f"reading has {len(reading)} characters, more than the limit {max_reading_len}")
    tokens = context_tokens(left_context, reading, vocab, ctx_max_len)
    nodes = lattice.nodes
    surfaces = [vocab.encode(node.surface) for node in nodes]
    lengths = np.array([len(s) for s in surfaces], dtype=np.int64)
    width = max(1, int(lengths.max()) if len(lengths) else 1)
    surface_ids = np.full((len(nodes), width), Vocab.PAD, dtype=np.int64)
    for i, ids in enumerate(surfaces):
        surface_ids[i, : len(ids)] = ids
    return SpecInputs(
        tokens=np.asarray(tokens, dtype=np.int64),
        read_offset=np.asarray(len(tokens) - len(reading), dtype=np.int64),
        node_start=np.array([n.start for n in nodes], dtype=np.int64),
        node_end=np.array([n.end for n in nodes], dtype=np.int64),
        node_lid=np.array([n.lid for n in nodes], dtype=np.int64),
        node_rid=np.array([n.rid for n in nodes], dtype=np.int64),
        node_cost=np.array([n.cost for n in nodes], dtype=np.float32),
        node_unk=np.array([n.is_unk for n in nodes], dtype=np.float32),
        surface_ids=surface_ids,
        surface_len=lengths,
    )
