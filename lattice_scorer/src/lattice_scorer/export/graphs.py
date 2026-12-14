"""The two spec §10.2 graphs, cut from a trained ``LatticeScorer`` (SYNTHESIS Settled "Graph split", "Cost input").

``CandEncoderGraph``: ``surface_ids [N, S]`` (PAD past the length),
``surface_len [N]`` -> ``cand_vec [N, D]``, the surface part of
``CandidateEncoder`` only: ``mlp`` of the masked mean-pooled shared character
embedding (length 0 pools to zeros), ``D = cand_hidden``. The lid/rid
embeddings, the cost and ``is_unk`` that ``CandidateEncoder.forward``
concatenates after it move into ``ScorerGraph``.

``ScorerGraph``: one sample, no batch axis and no mask (``tokens [L]``,
``read_offset []``, reading-relative ``node_start``/``node_end [N]``,
``cand_vec [N, D]``, ``node_lid``/``node_rid [N]``, raw Mozc ``node_cost [N]``,
``node_unk [N]``) -> ``node_score [N]``. It adds the batch axis in-graph,
runs ``ReadingEncoder`` with an all-true key mask, rebuilds the candidate
vector in ``CandidateEncoder.forward``'s order (``mlp``, lid, rid,
standardized cost, unk), standardizes the raw cost with the checkpoint
``cost_stats`` baked as fp32 constants (INTENT E5), and scores through
``LatticeScorer.score_nodes``. BOS/EOS (``node_start == node_end``) gather
index 0, so EOS at ``read_offset + n`` is never out of range, and score
exactly 0.0 (INTENT E4). Both graphs wrap one CPU fp32 eval-mode copy of the
caller's model (as ``evaluation.latency.timing_graph``); ``h_last`` models
are out of this export's scope (INTENT E11).
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from lattice_scorer.model import CostStats, LatticeScorer
from lattice_scorer.training.checkpoint import LoadedModel


class ExportError(RuntimeError):
    """The export, the saved-axis check, or the attachment cross-check failed (exit 1)."""


class CandEncoderGraph(nn.Module):
    def __init__(self, model: LatticeScorer) -> None:
        super().__init__()
        self.char_embedding = model.candidate_encoder.char_embedding
        self.mlp = model.candidate_encoder.mlp

    def forward(self, surface_ids: torch.Tensor, surface_len: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(surface_ids.shape[1], device=surface_ids.device)
        mask = (positions.unsqueeze(0) < surface_len.unsqueeze(1)).unsqueeze(-1).to(self.char_embedding.weight.dtype)
        emb = self.char_embedding(surface_ids) * mask
        pooled = emb.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.mlp(pooled)


class ScorerGraph(nn.Module):
    def __init__(self, model: LatticeScorer, cost_stats: CostStats) -> None:
        super().__init__()
        if model.config.h_last:
            raise ExportError("h_last models are outside this export (INTENT E11)")
        if not cost_stats.std > 0:
            raise ExportError(f"cost_stats.std must be positive, got {cost_stats.std}")
        self.model = model
        self.register_buffer("cost_mean", torch.tensor(cost_stats.mean, dtype=torch.float32), persistent=False)
        self.register_buffer("cost_std", torch.tensor(cost_stats.std, dtype=torch.float32), persistent=False)

    def forward(
        self,
        tokens: torch.Tensor,
        read_offset: torch.Tensor,
        node_start: torch.Tensor,
        node_end: torch.Tensor,
        cand_vec: torch.Tensor,
        node_lid: torch.Tensor,
        node_rid: torch.Tensor,
        node_cost: torch.Tensor,
        node_unk: torch.Tensor,
    ) -> torch.Tensor:
        model = self.model
        batch_tokens = tokens.unsqueeze(0)
        hidden = model.encoder(batch_tokens, torch.ones_like(batch_tokens, dtype=torch.bool))
        is_span = node_end > node_start
        zero = torch.zeros_like(node_start)
        span_start = torch.where(is_span, read_offset + node_start, zero)
        span_end = torch.where(is_span, read_offset + node_end - 1, zero)
        enc = model.candidate_encoder
        cost = (node_cost.float() - self.cost_mean) / self.cost_std
        cand = torch.cat(
            [
                cand_vec,
                enc.lid_embedding(node_lid),
                enc.rid_embedding(node_rid),
                cost.unsqueeze(-1),
                node_unk.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        raw = model.score_nodes(hidden, zero, span_start, span_end, zero[:1], cand)
        return torch.where(is_span, raw, torch.zeros_like(raw))


def build_graphs(loaded: LoadedModel) -> tuple[CandEncoderGraph, ScorerGraph]:
    """CPU fp32 eval-mode graphs over one copy of ``loaded.model`` (the caller's model is untouched)."""
    if loaded.model_config.h_last or loaded.model.config.h_last:
        raise ExportError("h_last checkpoints are outside this export (INTENT E11)")
    cpu = copy.deepcopy(loaded.model).to(device="cpu", dtype=torch.float32).eval()
    return CandEncoderGraph(cpu).eval(), ScorerGraph(cpu, loaded.cost_stats).eval()
