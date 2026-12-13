"""Character-level reading encoder (spec §7.1).

Input ``[left context] [SEP] [reading]`` token ids, right-padded; token +
learned position embeddings into a pre-LayerNorm Transformer encoder.
``direction`` selects the attention mask: ``causal`` (GPT-style, for later
incremental computation) or ``bidirectional``. Every attention call goes
through ``lattice_scorer.device.attention`` with
``ModelConfig.attention_backend`` (SYNTHESIS: MATH on ROCm via ``auto``);
causal mode passes ``is_causal`` together with the key-padding mask, which
the helper intersects, so padding never changes a real position's hidden
state. The character embedding is passed in so the candidate encoder can
share the same ``nn.Embedding`` object (spec §7.2).
"""

from __future__ import annotations

import torch
from torch import nn

from lattice_scorer.device import attention
from lattice_scorer.model.config import ModelConfig


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.d_model // config.heads
        self.causal = config.causal
        self.backend = config.attention_backend
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        y = attention(q, k, v, attn_mask=key_mask, is_causal=self.causal, backend=self.backend)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class EncoderLayer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = SelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.ffn),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), key_mask))
        return x + self.dropout(self.ffn(self.norm2(x)))


class ReadingEncoder(nn.Module):
    """``forward(tokens [B, T], token_mask [B, T]) -> hidden [B, T, d_model]``."""

    def __init__(self, config: ModelConfig, char_embedding: nn.Embedding) -> None:
        super().__init__()
        self.num_positions = config.num_positions
        self.char_embedding = char_embedding
        self.position_embedding = nn.Embedding(config.num_positions, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(EncoderLayer(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        t = tokens.shape[1]
        if t > self.num_positions:
            raise ValueError(
                f"{t} tokens exceed the position table ({self.num_positions} = ctx_max_len + 1 + max_reading_len)"
            )
        positions = torch.arange(t, device=tokens.device)
        x = self.dropout(self.char_embedding(tokens) + self.position_embedding(positions))
        key_mask = token_mask[:, None, None, :]
        for layer in self.layers:
            x = layer(x, key_mask)
        return self.norm(x)
