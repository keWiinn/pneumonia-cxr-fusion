"""Draw the GCAF-Net architecture diagram used in the paper.

    python scripts/draw_architecture.py --out paper/figures/architecture.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

VIT, CNN, FUS, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def box(ax, x, y, w, h, text, edge=INK, fill="white", alpha=0.13, fs=5.2):
    face = matplotlib.colors.to_rgba(edge if fill is None else fill, alpha if fill is None else 1)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=0.8, edgecolor=edge, facecolor=face))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, label=None, dashed=False, lpos=(0, 0.08)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, linewidth=0.7, color=INK,
                                 linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((p[0] + q[0]) / 2 + lpos[0], (p[1] + q[1]) / 2 + lpos[1], label, ha="center", va="bottom",
                fontsize=5.6, color=MUTED)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures/architecture.pdf", type=Path)
    args = ap.parse_args()
    plt.rcParams["font.family"] = "sans-serif"

    fig, ax = plt.subplots(figsize=(7.16, 2.35))
    ax.set_xlim(0, 15.75)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    box(ax, 0.0, 2.05, 1.1, 0.8, "CXR\n224×224")
    box(ax, 1.4, 2.05, 1.25, 0.8, "CLAHE\n+ augment")

    # global branch
    ax.add_patch(FancyBboxPatch((2.95, 3.0), 5.05, 1.55, boxstyle="round,pad=0.02,rounding_size=0.1",
                                linewidth=0.6, edgecolor=MUTED, facecolor="none", linestyle=(0, (3, 2))))
    ax.text(5.47, 4.62, "global branch", ha="center", fontsize=6, color=MUTED)
    box(ax, 3.1, 3.2, 2.15, 1.0, "DINOv2 ViT-S/14\n(frozen) + LoRA", edge=VIT, fill=None)
    box(ax, 5.55, 3.2, 2.3, 1.0, "softmax-weighted\nsum of blocks 9-12\n→ CLS + 256 tokens", edge=VIT, fill=None)

    # local branch
    ax.add_patch(FancyBboxPatch((2.95, 0.35), 5.05, 1.55, boxstyle="round,pad=0.02,rounding_size=0.1",
                                linewidth=0.6, edgecolor=MUTED, facecolor="none", linestyle=(0, (3, 2))))
    ax.text(5.47, 0.08, "local branch", ha="center", fontsize=6, color=MUTED)
    box(ax, 3.1, 0.7, 2.15, 1.0, "residual-SE CNN\n28×28 feature map", edge=CNN, fill=None)
    box(ax, 5.55, 0.7, 2.3, 1.0, "1×1 proj. + pos.\nemb. → 784 tokens", edge=CNN, fill=None)

    # fusion
    box(ax, 8.65, 1.0, 1.85, 2.9, "bidirectional\ncross-attention\n\nG ← L\nL ← G", edge=FUS, fill=None, alpha=0.16)
    box(ax, 10.85, 1.85, 1.6, 1.2, "gated fusion\nz·g + (1−z)·l", edge=FUS, fill=None, alpha=0.16)

    # heads and post-hoc
    box(ax, 12.75, 3.15, 1.3, 0.85, "pneumonia\nhead")
    box(ax, 12.75, 0.9, 1.3, 0.85, "subtype\nN / B / V")
    box(ax, 14.35, 3.15, 1.35, 0.85, "temperature\nscaling +\nval. threshold", fill="#f4f4f4", fs=4.8)
    box(ax, 14.35, 1.95, 1.35, 0.85, "MC dropout\n→ refer if\nuncertain", fill="#f4f4f4", fs=4.8)

    arrow(ax, (1.1, 2.45), (1.45, 2.45))
    arrow(ax, (2.6, 2.6), (3.1, 3.7))
    arrow(ax, (2.6, 2.3), (3.1, 1.2))
    arrow(ax, (5.25, 3.7), (5.55, 3.7))
    arrow(ax, (5.25, 1.2), (5.55, 1.2))
    arrow(ax, (7.85, 3.7), (8.65, 3.3))
    arrow(ax, (7.85, 1.2), (8.65, 1.6))
    arrow(ax, (10.5, 2.45), (10.85, 2.45))
    arrow(ax, (12.45, 2.75), (12.75, 3.5))
    arrow(ax, (12.45, 2.15), (12.75, 1.35))
    arrow(ax, (14.05, 3.57), (14.35, 3.57))
    arrow(ax, (12.45, 2.45), (14.35, 2.37), dashed=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.out.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    print("saved", args.out)


if __name__ == "__main__":
    main()
