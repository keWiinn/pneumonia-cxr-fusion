"""Local-texture CNN branch.

v1 used three plain double-conv blocks pooled to a single 128-d vector. The v2
branch uses residual blocks with squeeze-and-excitation and keeps the spatial
map (stride 8, 28x28 at 224 input) so the fusion module can attend over it.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SqueezeExcite(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch // reduction, 1), nn.ReLU(inplace=True),
            nn.Conv2d(ch // reduction, ch, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResSEBlock(nn.Module):
    def __init__(self, ic: int, oc: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ic, oc, 3, stride, 1, bias=False), nn.BatchNorm2d(oc), nn.ReLU(inplace=True),
            nn.Conv2d(oc, oc, 3, 1, 1, bias=False), nn.BatchNorm2d(oc),
            SqueezeExcite(oc),
        )
        self.skip = (nn.Identity() if ic == oc and stride == 1 else
                     nn.Sequential(nn.Conv2d(ic, oc, 1, stride, bias=False), nn.BatchNorm2d(oc)))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class LocalCNN(nn.Module):
    """Returns a (B, C, H/8, W/8) feature map."""

    def __init__(self, widths: tuple[int, ...] = (32, 64, 128, 192)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True),
        )
        stages = []
        ic = widths[0]
        for i, oc in enumerate(widths[1:]):
            stages.append(ResSEBlock(ic, oc, stride=2 if i < 2 else 1))
            stages.append(ResSEBlock(oc, oc))
            ic = oc
        self.stages = nn.Sequential(*stages)
        self.out_channels = ic

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))
