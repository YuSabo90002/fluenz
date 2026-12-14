"""Lattice scorer: span node scores and learnable-α edge scores (spec §7.3-§7.4).

Node ``[s, e)``: ``MLP(concat(h_s, h_e, h_e - h_s, cand_vec))`` with ``h_s``
the reading encoder's hidden state at reading position ``s`` and ``h_e`` at
``e - 1``; BOS/EOS score exactly 0. With ``config.h_last`` (M004, default
off) the MLP input is ``concat(h_s, h_e, h_e - h_s, h_last, cand_vec)`` with
``h_last`` the hidden state at the reading's last token; without it the
layout and parameter shapes are exactly M003's, so M003 weights load. Edge: ``-α * conn_cost[prev.rid][next.lid]``
with α a learnable scalar initialised to ``alpha_init`` (0.0009, M002
decision point 4). The Mozc cost enters only through the candidate encoder.

Numerics (SYNTHESIS "Training numerics"): encoders and MLPs may run under
bf16 autocast on GPU, but ``crf_loss`` needs fp32 ``[num_nodes]`` /
``[num_edges]`` tensors in global packed order, so node scores are returned
as fp32 and the α term is computed in fp32 outside any autocast region.
"""

from __future__ import annotations

import torch
from torch import nn

from lattice_scorer.model.candidate import CandidateEncoder
from lattice_scorer.model.config import ModelConfig
from lattice_scorer.model.encoder import ReadingEncoder
from lattice_scorer.model.features import ModelBatch
from lattice_scorer.model.vocab import Vocab


class LatticeScorer(nn.Module):
    def __init__(self, config: ModelConfig, vocab_size: int, num_pos_ids: int) -> None:
        super().__init__()
        if vocab_size <= Vocab.SEP:
            raise ValueError(f"vocab_size must exceed the special ids, got {vocab_size}")
        self.config = config
        char_embedding = nn.Embedding(vocab_size, config.d_model, padding_idx=Vocab.PAD)
        self.encoder = ReadingEncoder(config, char_embedding)
        self.candidate_encoder = CandidateEncoder(config, char_embedding, num_pos_ids)
        d = config.d_model
        self.node_mlp = nn.Sequential(
            nn.Linear((4 if config.h_last else 3) * d + self.candidate_encoder.output_dim, d),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(float(config.alpha_init), dtype=torch.float32))

    @property
    def char_embedding(self) -> nn.Embedding:
        return self.encoder.char_embedding

    def candidate_vectors(self, batch: ModelBatch) -> torch.Tensor:
        return self.candidate_encoder(
            batch.surface_ids, batch.surface_mask, batch.node_lid, batch.node_rid, batch.node_cost, batch.node_is_unk
        )

    def score_nodes(
        self,
        hidden: torch.Tensor,
        node_sample: torch.Tensor,
        span_start: torch.Tensor,
        span_end: torch.Tensor,
        reading_last: torch.Tensor,
        cand: torch.Tensor,
    ) -> torch.Tensor:
        """Raw fp32 node scores ``[N]`` before BOS/EOS zeroing.

        ``hidden`` ``[B, T, d]``; ``node_sample``/``span_start``/``span_end``
        ``[N]`` int64; ``reading_last`` ``[B]`` int64; ``cand`` ``[N, C]``.
        """
        h_s = hidden[node_sample, span_start]
        h_e = hidden[node_sample, span_end]
        parts = [h_s, h_e, h_e - h_s]
        if self.config.h_last:
            parts.append(hidden[node_sample, reading_last[node_sample]])
        parts.append(cand.to(h_s.dtype))
        return self.node_mlp(torch.cat(parts, dim=-1)).squeeze(-1).float()

    def forward(self, batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(batch.tokens, batch.token_mask)
        raw = self.score_nodes(
            hidden,
            batch.packed.node_sample,
            batch.span_start,
            batch.span_end,
            batch.reading_last,
            self.candidate_vectors(batch),
        )
        node_scores = torch.where(batch.is_span, raw, torch.zeros_like(raw))
        with torch.autocast(device_type=batch.packed.edge_conn_cost.device.type, enabled=False):
            edge_scores = -self.alpha.float() * batch.packed.edge_conn_cost.float()
        return node_scores, edge_scores
