"""The semester-6 (v1) model, kept unchanged as the reference baseline.

Attribute names match the original notebook so checkpoints saved by
``davit_optimal_B.py`` (``outputs_c/best_model_ema.pt``) load without remapping.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .dino import load_dinov2


class ConvBlock(nn.Module):
    def __init__(self, ic: int, oc: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ic, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU(),
            nn.Conv2d(oc, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DINOExtractor(nn.Module):
    def __init__(self, model: nn.Module | None = None):
        super().__init__()
        self.model = model if model is not None else load_dinov2("dinov2_vits14")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The hub model returns the normalised CLS token (B, 384).
        return self.model(x)


class FusionV1(nn.Module):
    """CLS embedding concatenated with a pooled 3-block CNN vector, then an MLP."""

    def __init__(self, vit_dim: int = 384, cnn_dim: int = 256, fused_dim: int = 512,
                 backbone: nn.Module | None = None):
        super().__init__()
        self.dino = DINOExtractor(backbone)
        self.cnn = nn.Sequential(
            ConvBlock(3, 32), nn.MaxPool2d(2),
            ConvBlock(32, 64), nn.MaxPool2d(2),
            ConvBlock(64, 128), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.cnn_fc = nn.Linear(128, cnn_dim)
        self.fuse = nn.Sequential(nn.Linear(vit_dim + cnn_dim, fused_dim), nn.ReLU(), nn.Dropout(0.3))
        self.classifier = nn.Linear(fused_dim, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        vit = self.dino(x)
        c = self.cnn_fc(self.cnn(x).flatten(1))
        return {"logits": self.classifier(self.fuse(torch.cat([vit, c], dim=1)))}

    def set_backbone_trainable(self, flag: bool) -> None:
        for p in self.dino.parameters():
            p.requires_grad_(flag)

    def param_groups(self, lr_head: float, lr_backbone: float, weight_decay: float) -> list[dict]:
        head = [p for n, p in self.named_parameters() if not n.startswith("dino.")]
        groups = [{"params": head, "lr": lr_head, "weight_decay": weight_decay}]
        bb = [p for p in self.dino.parameters() if p.requires_grad]
        if bb:
            groups.append({"params": bb, "lr": lr_backbone, "weight_decay": weight_decay})
        return groups
