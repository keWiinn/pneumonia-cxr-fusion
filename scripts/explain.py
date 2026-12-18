"""Dual-branch explanation figure for a trained GCAF-Net run.

    python scripts/explain.py --run runs/gcaf --n 4 --out paper/figures/explanations.pdf

Picks correctly classified normal and pneumonia test images plus the
highest-confidence errors, and plots: input, CNN Grad-CAM, DINOv2 CLS attention,
and the gate-weighted fused map.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxrfusion.data import CXRArrayDataset  # noqa: E402
from cxrfusion.explain import fused_explanation, overlay  # noqa: E402
from cxrfusion.metrics import softmax_pos  # noqa: E402
from cxrfusion.models import build_model  # noqa: E402


def pick_cases(y, p, thr, n_each):
    pred = (p >= thr).astype(int)
    conf = np.abs(p - thr)
    picks = []
    for cls in (0, 1):
        ok = np.where((y == cls) & (pred == cls))[0]
        picks += list(ok[np.argsort(-conf[ok])][:n_each])
    wrong = np.where(pred != y)[0]
    picks += list(wrong[np.argsort(-conf[wrong])][:n_each])
    return picks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/gcaf", type=Path)
    ap.add_argument("--n", default=2, type=int, help="cases per group (TN/TP/errors)")
    ap.add_argument("--out", default="paper/figures/explanations.pdf", type=Path)
    args = ap.parse_args()

    cfg = json.loads((args.run / "config.json").read_text())
    metrics = json.loads((args.run / "metrics.json").read_text())
    pred = np.load(args.run / "predictions.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg)
    model.load_state_dict(torch.load(args.run / "best_ema.pt", map_location=device))
    model.to(device).eval()

    ds = CXRArrayDataset(Path(cfg["data"]["cache_dir"]) / "test.npz", cfg["data"]["img_size"], False,
                         cfg["data"]["clahe"])
    p = softmax_pos(pred["test_logits_tta"], metrics["temperature"])
    idx = pick_cases(pred["test_y"], p, metrics["threshold"], args.n)

    cols = ["Input", "CNN Grad-CAM", "DINOv2 attention", "Fused (gate-weighted)"]
    fig, axes = plt.subplots(len(idx), 4, figsize=(7.0, 1.85 * len(idx)))
    names = ("Normal", "Pneumonia")
    for row, i in enumerate(idx):
        x, y, _ = ds[i]
        e = fused_explanation(model, x[None].to(device))
        gray = torch.nn.functional.interpolate(torch.from_numpy(np.array(ds.images[i])[None, None]).float(),
                                               size=x.shape[-1], mode="bilinear")[0, 0].numpy().astype(np.uint8)
        panels = [np.repeat(gray[..., None], 3, 2) / 255.0, overlay(gray, e["gradcam"][0]),
                  overlay(gray, e["attention"][0]), overlay(gray, e["fused"][0])]
        for c, img in enumerate(panels):
            ax = axes[row, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(cols[c], fontsize=8)
        verdict = "correct" if (p[i] >= metrics["threshold"]) == bool(y) else "error"
        axes[row, 0].set_ylabel(f"true {names[y]}\np={p[i]:.2f} ({verdict})", fontsize=7)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
