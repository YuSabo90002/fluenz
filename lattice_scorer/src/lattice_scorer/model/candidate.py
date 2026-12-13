"""Candidate encoder (spec §7.2).

Surface characters through the character embedding shared with the reading
encoder (the same ``nn.Embedding`` object), masked mean pooling, and a
2-layer MLP; concatenated with lid and rid embeddings, the standardized Mozc
cost, and ``is_unk``. It sees only per-node features, never reading-encoder
state, so its output is context-free and can be precomputed over the whole
dictionary (M005 export). In neural modes this is the only path by which the
Mozc cost reaches a node score (no ``-β·cost`` term; INTENT Scope: in, User
rulings item 3).
"""

from __future__ import annotations

import torch
from torch import nn

from lattice_scorer.model.config import ModelConfig


class CandidateEncoder(nn.Module):
    def __init__(self, config: ModelConfig, char_embedding: nn.Embedding, num_pos_ids: int) -> None:
        super().__init__()
        if num_pos_ids < 1:
            raise ValueError(f"num_pos_ids must be positive, got {num_pos_ids}")
        self.char_embedding = char_embedding
        self.mlp = nn.Sequential(
            nn.Linear(char_embedding.embedding_dim, config.cand_hidden),
            nn.GELU(),
            nn.Linear(config.cand_hidden, config.cand_hidden),
        )
        self.lid_embedding = nn.Embedding(num_pos_ids, config.pos_dim)
        self.rid_embedding = nn.Embedding(num_pos_ids, config.pos_dim)
        self.output_dim = config.cand_hidden + 2 * config.pos_dim + 2

    def forward(
        self,
        surface_ids: torch.Tensor,
        surface_mask: torch.Tensor,
        lid: torch.Tensor,
        rid: torch.Tensor,
        cost: torch.Tensor,
        is_unk: torch.Tensor,
    ) -> torch.Tensor:
        """``[N, S]`` surface ids/mask and ``[N]`` lid, rid, standardized cost, is_unk -> ``[N, output_dim]``."""
        mask = surface_mask.unsqueeze(-1).to(self.char_embedding.weight.dtype)
        emb = self.char_embedding(surface_ids) * mask
        pooled = emb.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return torch.cat(
            [
                self.mlp(pooled),
                self.lid_embedding(lid),
                self.rid_embedding(rid),
                cost.unsqueeze(-1).float(),
                is_unk.unsqueeze(-1).float(),
            ],
            dim=-1,
        )
