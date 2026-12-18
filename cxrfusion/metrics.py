"""Classification, calibration and statistical-testing utilities."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def softmax_pos(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """ECE over the predicted-class confidence, equal-width bins."""
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    mean_p, frac_pos, count = [], [], []
    for b in range(n_bins):
        m = idx == b
        count.append(int(m.sum()))
        mean_p.append(float(p[m].mean()) if m.any() else np.nan)
        frac_pos.append(float(y[m].mean()) if m.any() else np.nan)
    return {"mean_pred": mean_p, "frac_pos": frac_pos, "count": count}


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, pred),
        "auc": roc_auc_score(y, p),
        "ap": average_precision_score(y, p),
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "sensitivity": recall_score(y, pred),
        "specificity": tn / (tn + fp),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": expected_calibration_error(y, p),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> float:
    """Temperature scaling (Guo et al., 2017) fitted by NLL on held-out logits."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    fpr, tpr, thr = fpr[1:], tpr[1:], thr[1:]  # drop sklearn's +inf sentinel
    j = tpr - fpr
    return float(np.clip(thr[int(np.argmax(j))], 1e-6, 1 - 1e-6))


def bootstrap_ci(y: np.ndarray, p: np.ndarray, threshold: float, n_boot: int = 2000,
                 seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs for the headline metrics."""
    rng = np.random.default_rng(seed)
    keys = ("accuracy", "auc", "f1", "sensitivity", "specificity")
    samples = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        m = classification_metrics(y[idx], p[idx], threshold)
        for k in keys:
            samples[k].append(m[k])
    return {k: [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))]
            for k, v in samples.items()}


def mcnemar_exact(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar test on the discordant pairs of two classifiers."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b01 = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    b10 = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    n = b01 + b10
    p = 1.0 if n == 0 else binomtest(b01, n, 0.5).pvalue
    return {"a_only_correct": b01, "b_only_correct": b10, "p_value": float(p)}


def selective_risk(y: np.ndarray, p: np.ndarray, uncertainty: np.ndarray, threshold: float,
                   coverages=(1.0, 0.95, 0.9, 0.85, 0.8)) -> list[dict]:
    """Accuracy on the most-certain fraction of cases; the rest are referred to a reader."""
    order = np.argsort(uncertainty)
    pred = (p >= threshold).astype(int)
    rows = []
    for c in coverages:
        k = max(1, int(round(c * len(y))))
        keep = order[:k]
        rows.append({
            "coverage": c,
            "n_kept": k,
            "accuracy": float((pred[keep] == y[keep]).mean()),
            "sensitivity": float(pred[keep][y[keep] == 1].mean()) if (y[keep] == 1).any() else np.nan,
            "specificity": float(1 - pred[keep][y[keep] == 0].mean()) if (y[keep] == 0).any() else np.nan,
        })
    return rows
