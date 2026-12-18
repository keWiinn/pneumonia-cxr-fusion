"""Train one configuration and store its validation/test predictions.

    python scripts/train.py --config configs/gcaf.yaml
    python scripts/train.py --config configs/gcaf.yaml --set train.epochs=2 --set name=smoke

Outputs in runs/<name>/:
    best_ema.pt        EMA weights at the best validation AUC
    history.json       per-epoch curves
    predictions.npz    val/test logits (plain and flip-TTA), labels, subtypes, MC-dropout stats
    metrics.json       test metrics at 0.5 and at the validation-tuned threshold
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxrfusion.data import make_loaders  # noqa: E402
from cxrfusion.engine import mc_dropout_head, predict, train  # noqa: E402
from cxrfusion.metrics import classification_metrics, fit_temperature, softmax_pos, youden_threshold  # noqa: E402
from cxrfusion.models import build_model  # noqa: E402
from cxrfusion.utils import load_config, save_json, seed_everything  # noqa: E402


def evaluate_run(model, loaders, device, out_dir: Path, mc: bool) -> dict:
    _, val_loader, test_loader = loaders
    arrays = {}
    for split, loader in (("val", val_loader), ("test", test_loader)):
        res = predict(model, loader, device, tta=False, return_features=mc)
        arrays[f"{split}_logits"], aux, arrays[f"{split}_y"], arrays[f"{split}_subtype"] = res[:4]
        arrays[f"{split}_logits_tta"] = predict(model, loader, device, tta=True)[0]
        if aux is not None:
            arrays[f"{split}_aux_logits"] = aux
        if mc:
            arrays[f"{split}_mc_prob"], arrays[f"{split}_mc_entropy"] = mc_dropout_head(model, res[4])
    np.savez(out_dir / "predictions.npz", **arrays)

    # Calibration and threshold are fitted on validation only, then applied to test.
    temp = fit_temperature(arrays["val_logits_tta"], arrays["val_y"])
    p_val = softmax_pos(arrays["val_logits_tta"], temp)
    thr = youden_threshold(arrays["val_y"], p_val)
    p_test_raw = softmax_pos(arrays["test_logits"])
    p_test = softmax_pos(arrays["test_logits_tta"], temp)
    return {
        "temperature": temp,
        "threshold": thr,
        "test_plain@0.5": classification_metrics(arrays["test_y"], p_test_raw, 0.5),
        "test_tta_cal@0.5": classification_metrics(arrays["test_y"], p_test, 0.5),
        "test_tta_cal@thr": classification_metrics(arrays["test_y"], p_test, thr),
        "val_tta_cal@thr": classification_metrics(arrays["val_y"], p_val, thr),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.epochs=5")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.get("out_root", "runs")) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config.json")

    dc = cfg["data"]
    loaders = make_loaders(Path(dc["cache_dir"]), dc["img_size"], cfg["train"]["batch_size"],
                           dc["clahe"], dc.get("num_workers", 4), dc.get("split", "patient"))
    model = build_model(cfg)

    summary = {}
    if not args.eval_only:
        summary = train(model, loaders, cfg, out_dir, device)
    model.load_state_dict(torch.load(out_dir / "best_ema.pt", map_location=device))
    model.to(device)
    metrics = evaluate_run(model, loaders, device, out_dir, mc=cfg["model"]["arch"] == "gcaf")
    metrics.update(summary)
    save_json(metrics, out_dir / "metrics.json")

    m = metrics["test_tta_cal@thr"]
    print(f"[{cfg['name']}] TEST acc={m['accuracy']:.4f} auc={m['auc']:.4f} f1={m['f1']:.4f} "
          f"sens={m['sensitivity']:.4f} spec={m['specificity']:.4f} thr={metrics['threshold']:.3f}")


if __name__ == "__main__":
    main()
