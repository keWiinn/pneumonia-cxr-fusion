"""DINOv2 backbone with optional LoRA adaptation and multi-layer token output."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen and B initialised to zero."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    @property
    def weight(self) -> torch.Tensor:  # used by DINOv2 code paths that read qkv.weight
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.drop(x))) * self.scale


def load_dinov2(name: str = "dinov2_vits14") -> nn.Module:
    return torch.hub.load("facebookresearch/dinov2", name, verbose=False)


class DINOv2Backbone(nn.Module):
    """Wraps a DINOv2 ViT.

    adapt:
        "frozen" - no backbone parameters are trained
        "lora"   - LoRA adapters on the qkv projection of every block
        "full"   - every backbone parameter is trainable (v1 behaviour)

    forward() returns (cls, tokens):
        cls     (B, D)                 class token of the last block
        tokens  (B, n_layers, N, D)    patch tokens of the last ``n_layers`` blocks
    """

    def __init__(self, name: str = "dinov2_vits14", adapt: str = "lora", n_layers: int = 4,
                 lora_rank: int = 8, lora_alpha: float = 16.0, model: nn.Module | None = None):
        super().__init__()
        self.vit = model if model is not None else load_dinov2(name)
        self.embed_dim = self.vit.embed_dim
        self.patch_size = self.vit.patch_size
        self.n_layers = n_layers
        self.adapt = adapt

        for p in self.vit.parameters():
            p.requires_grad_(adapt == "full")
        if adapt == "lora":
            for blk in self.vit.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=lora_rank, alpha=lora_alpha)
        elif adapt not in ("frozen", "full"):
            raise ValueError(f"Unknown adapt mode: {adapt}")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outs = self.vit.get_intermediate_layers(x, n=self.n_layers, return_class_token=True, norm=True)
        tokens = torch.stack([o[0] for o in outs], dim=1)
        cls = outs[-1][1]
        return cls, tokens

    @property
    def last_attn(self) -> nn.Module:
        return self.vit.blocks[-1].attn
