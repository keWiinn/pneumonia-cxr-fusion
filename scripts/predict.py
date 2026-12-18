"""Run a trained model on one chest X-ray and save an explanation overlay.

    python scripts/predict.py --run runs/gcaf --image path/to/xray.jpeg --save heatmap.png

The output uses the run's fitted temperature and validation threshold, and
reports MC-dropout uncertainty with a referral flag when it is above the
validation 90th-percentile entropy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxrfusion.data import apply_clahe, build_transforms, load_resized  # noqa: E402
from cxrfusion.engine import mc_dropout_head  # noqa: E402
from cxrfusion.explain import fused_explanation, overlay  # noqa: E402
from cxrfusion.models import build_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/gcaf", type=Path)
    ap.add_argument("--image", required=True)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    cfg = json.loads((args.run / "config.json").read_text())
    metrics = json.loads((args.run / "metrics.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg)
    model.load_state_dict(torch.load(args.run / "best_ema.pt", map_location=device))
    model.to(device).eval()

    gray = load_resized(args.image, 256)
    if cfg["data"]["clahe"]:
        gray = apply_clahe(gray)
    x = build_transforms(cfg["data"]["img_size"], train=False)(torch.from_numpy(gray)[None].expand(3, -1, -1))
    x = x[None].to(device)

    with torch.no_grad():
        logits = 0.5 * (model(x)["logits"] + model(torch.flip(x, dims=[3]))["logits"]).float()
    prob = torch.softmax(logits / metrics["temperature"], 1)[0, 1].item()
    label = "PNEUMONIA" if prob >= metrics["threshold"] else "NORMAL"
    print(f"P(pneumonia) = {prob:.3f}  threshold = {metrics['threshold']:.3f}  ->  {label}")

    if cfg["model"]["arch"] == "gcaf":
        with torch.no_grad():
            feats = model.norm(model.features(x)).float().cpu()
        _, ent = mc_dropout_head(model, feats)
        val_ent = np.load(args.run / "predictions.npz")["val_mc_entropy"]
        cutoff = float(np.quantile(val_ent, 0.9))
        flag = "REFER to radiologist" if ent[0] > cutoff else "confident"
        print(f"uncertainty (entropy) = {ent[0]:.3f}  (referral cutoff {cutoff:.3f})  ->  {flag}")

    if args.save:
        import matplotlib.pyplot as plt

        e = fused_explanation(model, x)
        size = x.shape[-1]
        g = np.array(torch.nn.functional.interpolate(torch.from_numpy(gray)[None, None].float(), size=size,
                                                     mode="bilinear")[0, 0]).astype(np.uint8)
        heat = e.get("fused", e["gradcam"])[0]
        plt.imsave(args.save, overlay(g, heat))
        print("saved", args.save)


if __name__ == "__main__":
    main()
