"""GCAF-Net: Gated Cross-Attention Fusion of DINOv2 and CNN features (v2 model).

Pipeline per image:
  1. DINOv2 ViT-S/14 (LoRA-adapted) -> CLS + patch tokens of the last L blocks
  2. learned layer aggregation      -> one 16x16 token grid (+ CLS)
  3. residual-SE CNN                 -> 28x28 local feature map -> tokens
  4. bidirectional cross-attention between the two token sets
  5. gated fusion of the pooled global and local vectors
  6. main head (normal / pneumonia) + auxiliary head (normal / bacterial / viral)

Every component can be switched off for ablations through the constructor.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .cnn import LocalCNN
from .dino import DINOv2Backbone
from .fusion import BidirectionalCrossFusion, ConcatFusion, GatedFusion, LayerAggregator

FUSIONS = ("xattn_gate", "xattn_concat", "gate", "concat")


class GCAFNet(nn.Module):
    def __init__(self, branches: str = "both", fusion: str = "xattn_gate", adapt: str = "lora",
                 n_layers: int = 4, lora_rank: int = 8, img_size: int = 224, dropout: float = 0.3,
                 heads: int = 6, backbone: nn.Module | None = None, dino_name: str = "dinov2_vits14"):
        super().__init__()
        if branches not in ("both", "vit", "cnn"):
            raise ValueError(branches)
        if fusion not in FUSIONS:
            raise ValueError(fusion)
        self.branches, self.fusion_mode = branches, fusion
        self.use_vit = branches in ("both", "vit")
        self.use_cnn = branches in ("both", "cnn")

        dim = 384
        if self.use_vit:
            self.dino = DINOv2Backbone(dino_name, adapt=adapt, n_layers=n_layers, lora_rank=lora_rank,
                                       model=backbone)
            dim = self.dino.embed_dim
            self.layer_agg = LayerAggregator(n_layers)
        self.dim = dim

        if self.use_cnn:
            self.cnn = LocalCNN()
            self.cnn_proj = nn.Conv2d(self.cnn.out_channels, dim, 1)
            grid = img_size // 8
            self.cnn_pos = nn.Parameter(torch.zeros(1, grid * grid, dim))
            nn.init.trunc_normal_(self.cnn_pos, std=0.02)

        if branches == "both":
            self.xattn = BidirectionalCrossFusion(dim, heads) if fusion.startswith("xattn") else None
            self.fuse = GatedFusion(dim) if fusion.endswith("gate") else ConcatFusion(dim)

        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(dim, 2)
        self.aux_head = nn.Linear(dim, 3)

    # ------------------------------------------------------------------ #
    def global_tokens(self, x: torch.Tensor) -> torch.Tensor:
        cls, tokens = self.dino(x)
        patches = self.layer_agg(tokens)
        return torch.cat([cls.unsqueeze(1), patches], dim=1)  # (B, 1+N, D)

    def local_tokens(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.cnn_proj(self.cnn(x))
        return fmap.flatten(2).transpose(1, 2) + self.cnn_pos  # (B, HW, D)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if self.branches == "vit":
            g = self.global_tokens(x)
            return 0.5 * (g[:, 0] + g[:, 1:].mean(1))
        if self.branches == "cnn":
            return self.local_tokens(x).mean(1)

        g, l = self.global_tokens(x), self.local_tokens(x)
        if self.xattn is not None:
            g, l = self.xattn(g, l)
            g_vec = g[:, 0]
        else:
            g_vec = 0.5 * (g[:, 0] + g[:, 1:].mean(1))
        return self.fuse(g_vec, l.mean(1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.drop(self.norm(self.features(x)))
        return {"logits": self.head(f), "aux_logits": self.aux_head(f)}

    # ------------------------------------------------------------------ #
    def param_groups(self, lr_head: float, lr_backbone: float, weight_decay: float) -> list[dict]:
        backbone, head = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (backbone if name.startswith("dino.") else head).append(p)
        groups = [{"params": head, "lr": lr_head, "weight_decay": weight_decay}]
        if backbone:
            groups.append({"params": backbone, "lr": lr_backbone, "weight_decay": weight_decay})
        return groups

    @property
    def gate_value(self) -> torch.Tensor | None:
        fuse = getattr(self, "fuse", None)
        return None if fuse is None else fuse.last_gate
