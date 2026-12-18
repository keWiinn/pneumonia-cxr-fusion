"""Aggregate finished runs into tables, statistics and paper figures.

    python scripts/analyze.py --runs runs --out results --figures paper/figures

Reads runs/<name>/{metrics.json,history.json,predictions.npz} and writes
results/summary.json, results/tables/*.{md,tex} and the PDF figures used in
the paper. Nothing here retrains a model.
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
from sklearn.metrics import (confusion_matrix, precision_recall_curve, roc_auc_score,  # noqa: E402
                             roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxrfusion.metrics import (bootstrap_ci, classification_metrics, mcnemar_exact,  # noqa: E402
                               reliability_bins, selective_risk, softmax_pos)
from cxrfusion.utils import save_json  # noqa: E402

# Validated categorical palette (slots 1-3), recessive inks.
C_MAIN, C_BASE, C_ALT = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

LABELS = {
    "gcaf": "GCAF-Net (ours, v2)",
    "v1_baseline": "v1 DINOv2+CNN concat",
    "v1_image_split": "v1 (image-level split)",
    "cnn_only": "CNN branch only",
    "vit_only": "DINOv2-LoRA only",
    "no_xattn": "w/o cross-attention",
    "no_gate": "w/o gate (concat)",
    "frozen": "w/o LoRA (frozen ViT)",
    "single_layer": "w/o multi-layer agg.",
    "no_aux": "w/o auxiliary head",
    "no_clahe": "w/o CLAHE",
}
COMPARISON = ["cnn_only", "vit_only", "v1_baseline", "gcaf"]
ABLATIONS = ["gcaf", "no_xattn", "no_gate", "frozen", "single_layer", "no_aux", "no_clahe"]


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def load_runs(root: Path) -> dict:
    runs = {}
    for d in sorted(root.iterdir()):
        if (d / "metrics.json").exists() and (d / "predictions.npz").exists():
            runs[d.name] = {
                "metrics": json.loads((d / "metrics.json").read_text()),
                "history": json.loads((d / "history.json").read_text()) if (d / "history.json").exists() else None,
                "pred": dict(np.load(d / "predictions.npz")),
                "dir": d,
            }
    return runs


def calibrated_test_probs(run: dict) -> tuple[np.ndarray, np.ndarray, float]:
    m, p = run["metrics"], run["pred"]
    return p["test_y"], softmax_pos(p["test_logits_tta"], m["temperature"]), m["threshold"]


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def fmt(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def write_table(rows: list[list[str]], header: list[str], out: Path, caption: str) -> None:
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    out.with_suffix(".md").write_text(f"{caption}\n\n" + "\n".join(md) + "\n")
    tex = [" & ".join(header) + r" \\ \midrule"] + [" & ".join(r) + r" \\" for r in rows]
    out.with_suffix(".tex").write_text("\n".join(tex).replace("%", r"\%").replace("_", r"\_") + "\n")


def metric_row(name: str, run: dict, key: str = "test_tta_cal@thr") -> list[str]:
    m = run["metrics"][key]
    params = run["metrics"].get("params", {}).get("trainable", float("nan"))
    return [LABELS.get(name, name), f"{params / 1e6:.2f}M", fmt(m["accuracy"]), fmt(m["auc"]), fmt(m["f1"]),
            fmt(m["sensitivity"]), fmt(m["specificity"]), fmt(m["ece"])]


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_roc_pr(runs: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    series = [(n, c) for n, c in (("gcaf", C_MAIN), ("v1_baseline", C_BASE), ("vit_only", C_ALT)) if n in runs]
    for name, colour in series:
        y, p, _ = calibrated_test_probs(runs[name])
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=colour, label=f"{LABELS[name]} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, color=colour, label=LABELS[name])
    axes[0].plot([0, 1], [0, 1], ls="--", color=INK2, lw=0.8)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC, test set")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall, test set", ylim=(0.6, 1.01))
    axes[0].legend(loc="lower right")
    axes[1].legend(loc="lower left")
    fig.savefig(out / "roc_pr.pdf")
    plt.close(fig)


def fig_curves(runs: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for name, colour in (("gcaf", C_MAIN), ("v1_baseline", C_BASE)):
        if name not in runs or not runs[name]["history"]:
            continue
        h = runs[name]["history"]["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["val_loss"] for r in h], color=colour, label=LABELS[name])
        axes[1].plot(ep, [r["val_auc"] for r in h], color=colour, label=LABELS[name])
    axes[0].set(xlabel="Epoch", ylabel="Validation loss (EMA)", title="(a) Validation loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation ROC-AUC (EMA)", title="(b) Validation AUC")
    axes[0].legend()
    fig.savefig(out / "training_curves.pdf")
    plt.close(fig)


def fig_reliability(run: dict, out: Path) -> dict:
    p = run["pred"]
    y = p["test_y"]
    before = softmax_pos(p["test_logits_tta"])
    after = softmax_pos(p["test_logits_tta"], run["metrics"]["temperature"])
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.plot([0, 1], [0, 1], ls="--", color=INK2, lw=0.8, label="Perfect calibration")
    stats = {}
    for probs, colour, lab in ((before, C_BASE, "Before scaling"), (after, C_MAIN, "After temperature scaling")):
        b = reliability_bins(y, probs, 10)
        mp, fp = np.array(b["mean_pred"]), np.array(b["frac_pos"])
        ok = ~np.isnan(mp)
        m = classification_metrics(y, probs)
        ax.plot(mp[ok], fp[ok], marker="o", ms=4, color=colour, label=f"{lab} (ECE {m['ece']:.3f})")
        stats[lab] = {"ece": m["ece"], "brier": m["brier"]}
    ax.set(xlabel="Mean predicted probability", ylabel="Observed pneumonia fraction",
           title="Reliability diagram, GCAF-Net (test)")
    ax.legend(loc="upper left")
    fig.savefig(out / "reliability.pdf")
    plt.close(fig)
    return stats


def fig_selective(run: dict, out: Path) -> list[dict]:
    p, m = run["pred"], run["metrics"]
    y, prob, unc = p["test_y"], p["test_mc_prob"], p["test_mc_entropy"]
    thr = m["threshold"]
    cov = np.linspace(0.5, 1.0, 51)
    acc = [r["accuracy"] for r in selective_risk(y, prob, unc, thr, cov)]
    rng = np.random.default_rng(0)
    rand = [r["accuracy"] for r in selective_risk(y, prob, rng.random(len(y)), thr, cov)]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(cov * 100, np.array(acc) * 100, color=C_MAIN, label="Refer most-uncertain (MC dropout)")
    ax.plot(cov * 100, np.array(rand) * 100, color=C_BASE, ls="--", label="Refer at random")
    ax.set(xlabel="Coverage: cases decided automatically (%)", ylabel="Accuracy on retained cases (%)",
           title="Uncertainty-based referral (test)")
    ax.invert_xaxis()
    ax.legend(loc="lower left")
    fig.savefig(out / "selective.pdf")
    plt.close(fig)
    return selective_risk(y, prob, unc, thr)


def fig_confusion(runs: dict, out: Path) -> None:
    names = [n for n in ("v1_baseline", "gcaf") if n in runs]
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names) / 1.4, 2.4))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        y, p, thr = calibrated_test_probs(runs[name])
        cm = confusion_matrix(y, (p >= thr).astype(int))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color=INK, fontsize=9)
        ax.set_xticks([0, 1], ["Normal", "Pneumonia"])
        ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
        ax.set(xlabel="Predicted", ylabel="True", title=LABELS[name])
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(out / "confusion.pdf")
    plt.close(fig)


def fig_ablation(runs: dict, out: Path) -> None:
    names = [n for n in ABLATIONS if n in runs]
    aucs = [runs[n]["metrics"]["test_tta_cal@thr"]["auc"] for n in names]
    f1s = [runs[n]["metrics"]["test_tta_cal@thr"]["f1"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    ypos = np.arange(len(names))[::-1]
    for ax, vals, title in ((axes[0], aucs, "Test ROC-AUC"), (axes[1], f1s, "Test F1")):
        colours = [C_MAIN if n == "gcaf" else "#9fb8d6" for n in names]
        ax.barh(ypos, vals, color=colours, height=0.6)
        lo = min(vals) - 0.02
        ax.set_xlim(lo, 1.0)
        for yv, v in zip(ypos, vals):
            ax.text(v + 0.001, yv, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [LABELS[n] for n in names])
    fig.savefig(out / "ablation.pdf")
    plt.close(fig)


def fig_gate_layers(run: dict, out: Path) -> dict:
    h = run["history"]["history"] if run["history"] else []
    state = torch.load(run["dir"] / "best_ema.pt", map_location="cpu")
    key = next((k for k in state if k.endswith("layer_agg.logits")), None)
    weights = state[key].softmax(0).numpy() if key else None
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    if h and "gate_mean" in h[0]:
        axes[0].plot([r["epoch"] for r in h], [r["gate_mean"] for r in h], color=C_MAIN, marker="o", ms=3)
        axes[0].axhline(0.5, ls="--", color=INK2, lw=0.8)
        axes[0].set(xlabel="Epoch", ylabel="Mean gate z (1 = global)", title="(a) Fusion gate on validation")
    if weights is not None:
        n = len(weights)
        axes[1].bar([f"block {12 - n + i + 1}" for i in range(n)], weights, color=C_MAIN, width=0.6)
        axes[1].set(ylabel="Softmax weight", title="(b) Learned DINOv2 layer weights")
        axes[1].grid(axis="x", visible=False)
    fig.savefig(out / "gate_layers.pdf")
    plt.close(fig)
    return {"layer_weights": weights.tolist() if weights is not None else None,
            "final_gate": h[-1].get("gate_mean") if h else None}


# --------------------------------------------------------------------------- #

def subtype_metrics(run: dict) -> dict | None:
    p = run["pred"]
    if "test_aux_logits" not in p:
        return None
    aux, sub = p["test_aux_logits"], p["test_subtype"]
    pred = aux.argmax(1)
    pos = sub > 0
    z = aux[pos][:, 1:] - aux[pos][:, 1:].max(1, keepdims=True)
    p_viral = np.exp(z[:, 1]) / np.exp(z).sum(1)
    return {"three_class_accuracy": float((pred == sub).mean()),
            "bacterial_vs_viral_auc": float(roc_auc_score(sub[pos] == 2, p_viral)),
            "bacterial_vs_viral_accuracy": float(((p_viral >= 0.5) == (sub[pos] == 2)).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    ap.add_argument("--figures", default="paper/figures", type=Path)
    ap.add_argument("--split-info", default="data/cache/split_info.json", type=Path)
    args = ap.parse_args()
    style()
    runs = load_runs(args.runs)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    print("runs:", list(runs))

    summary: dict = {"runs": {}}
    for name, r in runs.items():
        m = r["metrics"]
        summary["runs"][name] = {k: m[k] for k in ("temperature", "threshold", "best_val_auc", "train_minutes",
                                                   "params", "test_plain@0.5", "test_tta_cal@0.5",
                                                   "test_tta_cal@thr") if k in m}

    header = ["Model", "Trainable", "Acc", "AUC", "F1", "Sens", "Spec", "ECE"]
    write_table([metric_row(n, runs[n]) for n in COMPARISON if n in runs], header,
                args.out / "tables" / "comparison", "Test set, flip-TTA, temperature-scaled, validation threshold.")
    write_table([metric_row(n, runs[n], "test_plain@0.5") for n in COMPARISON if n in runs], header,
                args.out / "tables" / "comparison_plain", "Test set, single pass, threshold 0.5 (v1 protocol).")
    write_table([metric_row(n, runs[n]) for n in ABLATIONS if n in runs], header,
                args.out / "tables" / "ablation", "Ablations, same protocol as the comparison table.")

    if "gcaf" in runs:
        y, p, thr = calibrated_test_probs(runs["gcaf"])
        summary["gcaf_bootstrap_ci"] = bootstrap_ci(y, p, thr)
        pred_g = (p >= thr).astype(int)
        summary["mcnemar_vs_gcaf"] = {}
        for other in runs:
            if other in ("gcaf", "v1_image_split"):
                continue
            yo, po, to = calibrated_test_probs(runs[other])
            summary["mcnemar_vs_gcaf"][other] = mcnemar_exact(y, pred_g, (po >= to).astype(int))
        if "v1_baseline" in runs:
            yb, pb, _ = calibrated_test_probs(runs["v1_baseline"])
            summary["v1_bootstrap_ci"] = bootstrap_ci(yb, pb, runs["v1_baseline"]["metrics"]["threshold"])
        summary["calibration"] = fig_reliability(runs["gcaf"], args.figures)
        summary["selective"] = fig_selective(runs["gcaf"], args.figures)
        summary["subtype"] = subtype_metrics(runs["gcaf"])
        summary["gate_layers"] = fig_gate_layers(runs["gcaf"], args.figures)
        # Effect of each post-hoc stage on GCAF.
        gm = runs["gcaf"]["metrics"]
        summary["posthoc_stages"] = {k: {kk: gm[k][kk] for kk in ("accuracy", "auc", "f1", "sensitivity",
                                                                  "specificity", "ece", "brier")}
                                     for k in ("test_plain@0.5", "test_tta_cal@0.5", "test_tta_cal@thr")}

    leak = {}
    for name in ("v1_image_split", "v1_baseline"):
        if name in runs:
            leak[name] = {"best_val_auc": runs[name]["metrics"]["best_val_auc"],
                          "test_auc": runs[name]["metrics"]["test_plain@0.5"]["auc"],
                          "test_acc": runs[name]["metrics"]["test_plain@0.5"]["accuracy"]}
    if args.split_info.exists():
        leak["split_info"] = json.loads(args.split_info.read_text())
    summary["leakage"] = leak

    fig_roc_pr(runs, args.figures)
    fig_curves(runs, args.figures)
    fig_confusion(runs, args.figures)
    fig_ablation(runs, args.figures)
    save_json(summary, args.out / "summary.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
