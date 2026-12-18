"""Training and inference loops."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from tqdm import tqdm

from .metrics import classification_metrics, softmax_pos
from .utils import count_parameters, save_json


def cosine_with_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def build_optimizer(model: nn.Module, tc: dict) -> torch.optim.Optimizer:
    groups = model.param_groups(tc["lr_head"], tc["lr_backbone"], tc["weight_decay"])
    return torch.optim.AdamW(groups)


@torch.no_grad()
def predict(model: nn.Module, loader, device, tta: bool = False, return_features: bool = False):
    """Returns logits (N, 2), aux logits or None, labels, subtypes[, pre-head features]."""
    model.eval()
    logits, aux, ys, subs, feats = [], [], [], [], []
    for x, y, s in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
            lg = out["logits"].float()
            if tta:
                lg = 0.5 * (lg + model(torch.flip(x, dims=[3]))["logits"].float())
            if return_features:
                feats.append(model.norm(model.features(x)).float().cpu())
        logits.append(lg.cpu())
        if "aux_logits" in out:
            aux.append(out["aux_logits"].float().cpu())
        ys.append(y)
        subs.append(s)
    res = [torch.cat(logits).numpy(), torch.cat(aux).numpy() if aux else None,
           torch.cat(ys).numpy(), torch.cat(subs).numpy()]
    if return_features:
        res.append(torch.cat(feats))
    return tuple(res)


@torch.no_grad()
def mc_dropout_head(model: nn.Module, feats: torch.Tensor, passes: int = 30, p: float | None = None,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """MC dropout on the classification head (features are computed once).

    Returns mean pneumonia probability and its predictive entropy per sample.
    """
    g = torch.Generator().manual_seed(seed)
    rate = model.drop.p if p is None else p
    head = copy.deepcopy(model.head).cpu().float()
    probs = []
    for _ in range(passes):
        mask = (torch.rand(feats.shape, generator=g) > rate).float() / (1 - rate)
        probs.append(torch.softmax(head(feats * mask), dim=1)[:, 1])
    probs = torch.stack(probs).mean(0).clamp(1e-6, 1 - 1e-6).numpy()
    entropy = -(probs * np.log(probs) + (1 - probs) * np.log(1 - probs))
    return probs, entropy


def train(model: nn.Module, loaders, cfg: dict, out_dir: Path, device: torch.device) -> dict:
    tc = cfg["train"]
    train_loader, val_loader, _ = loaders
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    freeze_epochs = tc.get("freeze_epochs", 0)
    if freeze_epochs and hasattr(model, "set_backbone_trainable"):
        model.set_backbone_trainable(False)

    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(tc["ema_decay"]), use_buffers=True)
    opt = build_optimizer(model, tc)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    steps_per_epoch = len(train_loader)
    total_steps = tc["epochs"] * steps_per_epoch
    warmup = int(tc.get("warmup_epochs", 0) * steps_per_epoch)
    schedule = tc.get("schedule", "cosine")
    base_lrs = [g["lr"] for g in opt.param_groups]

    aux_w = tc.get("aux_weight", 0.0)
    smoothing = tc.get("label_smoothing", 0.0)
    select_on = tc.get("select_on", "ema")

    history, best_auc, step = [], -1.0, 0
    params_info = count_parameters(model)
    print(f"[{cfg['name']}] params: {params_info}")
    t0 = time.time()

    for epoch in range(1, tc["epochs"] + 1):
        if freeze_epochs and epoch == freeze_epochs + 1:
            model.set_backbone_trainable(True)
            opt = build_optimizer(model, tc)
            base_lrs = [g["lr"] for g in opt.param_groups]
            print(f"[{cfg['name']}] backbone unfrozen at epoch {epoch}")

        model.train()
        run_loss, n = 0.0, 0
        for x, y, s in tqdm(train_loader, desc=f"{cfg['name']} {epoch}/{tc['epochs']}", leave=False):
            if schedule == "cosine":
                f = cosine_with_warmup(step, total_steps, warmup)
                for g, lr in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr * f
            x, y, s = x.to(device, non_blocking=True), y.to(device), s.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x)
                loss = F.cross_entropy(out["logits"], y, label_smoothing=smoothing)
                if aux_w > 0 and "aux_logits" in out:
                    loss = loss + aux_w * F.cross_entropy(out["aux_logits"], s, label_smoothing=smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tc.get("grad_clip"):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            ema.update_parameters(model)
            run_loss += loss.item() * len(y)
            n += len(y)
            step += 1

        ema_logits, _, vy, _ = predict(ema.module, val_loader, device)
        ema_m = classification_metrics(vy, softmax_pos(ema_logits))
        row = {"epoch": epoch, "train_loss": run_loss / n,
               "val_loss": float(F.cross_entropy(torch.tensor(ema_logits), torch.tensor(vy))),
               "val_auc": ema_m["auc"], "val_acc": ema_m["accuracy"], "val_f1": ema_m["f1"]}
        if select_on == "raw":
            raw_logits, _, _, _ = predict(model, val_loader, device)
            raw_m = classification_metrics(vy, softmax_pos(raw_logits))
            row.update(raw_val_auc=raw_m["auc"], raw_val_acc=raw_m["accuracy"])
        gate = getattr(ema.module, "gate_value", None)
        if gate is not None:
            row["gate_mean"] = float(gate.mean())
        history.append(row)

        crit = row["raw_val_auc"] if select_on == "raw" else row["val_auc"]
        msg = " ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch")
        print(f"[{cfg['name']}] epoch {epoch:02d} {msg}")
        if crit > best_auc:
            best_auc = crit
            torch.save(ema.module.state_dict(), out_dir / "best_ema.pt")

    elapsed = time.time() - t0
    params_info = count_parameters(model)  # recount: freeze-unfreeze runs end fully trainable
    summary = {"best_val_auc": best_auc, "train_minutes": elapsed / 60,
               "best_epoch": int(np.argmax([r["raw_val_auc" if select_on == "raw" else "val_auc"]
                                            for r in history]) + 1),
               "params": params_info}
    save_json({"history": history, **summary}, out_dir / "history.json")
    return summary
