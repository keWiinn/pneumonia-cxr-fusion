"""Fusion modules for global (ViT) and local (CNN) token sets."""

from __future__ import annotations

import torch
import torch.nn as nn


class LayerAggregator(nn.Module):
    """Softmax-weighted sum over the last L transformer blocks' patch tokens."""

    def __init__(self, n_layers: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_layers))

    @property
    def weights(self) -> torch.Tensor:
        return self.logits.softmax(0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # (B, L, N, D) -> (B, N, D)
        return torch.einsum("l,blnd->bnd", self.weights, tokens)


class CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention: queries from one branch read the other branch."""

    def __init__(self, dim: int, heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        kv_n = self.norm_kv(kv)
        q = q + self.attn(self.norm_q(q), kv_n, kv_n, need_weights=False)[0]
        return q + self.ff(self.norm_ff(q))


class BidirectionalCrossFusion(nn.Module):
    """ViT tokens attend to CNN tokens and vice versa, in parallel."""

    def __init__(self, dim: int, heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.g2l = CrossAttentionBlock(dim, heads, dropout)  # global queries, local keys
        self.l2g = CrossAttentionBlock(dim, heads, dropout)  # local queries, global keys

    def forward(self, g: torch.Tensor, l: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.g2l(g, l), self.l2g(l, g)


class GatedFusion(nn.Module):
    """z = sigmoid(W [g; l]); out = z * g + (1 - z) * l, per channel.

    The mean gate value is logged as a measure of how much the prediction
    relies on the global branch.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.Sigmoid())
        self.last_gate: torch.Tensor | None = None

    def forward(self, g: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
        z = self.gate(torch.cat([g, l], dim=-1))
        self.last_gate = z.detach()
        return z * g + (1 - z) * l


class ConcatFusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())
        self.last_gate = None

    def forward(self, g: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([g, l], dim=-1))
