"""Dual-branch explanations.

* Grad-CAM on the last stage of the local CNN branch (fine texture evidence).
* CLS-to-patch self-attention of the final DINOv2 block (global evidence).
* A fused map: the two normalised maps weighted by the mean fusion gate, so the
  overlay reflects how much the prediction actually relied on each branch.

v1 only produced Grad-CAM for its small CNN branch, which ignored the
transformer branch that carries most of the decision.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _normalise(m: torch.Tensor) -> torch.Tensor:
    m = m - m.amin(dim=(-2, -1), keepdim=True)
    return m / (m.amax(dim=(-2, -1), keepdim=True) + 1e-8)


def gradcam_cnn(model, x: torch.Tensor, target: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Grad-CAM over ``model.cnn`` output. Returns (cam (B,H,W) in [0,1], logits)."""
    acts = {}

    def hook(_, __, out):
        out.retain_grad()
        acts["a"] = out

    layer = model.cnn.stages[-1] if hasattr(model.cnn, "stages") else model.cnn[-2]
    h = layer.register_forward_hook(hook)
    try:
        model.eval()
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = model(x)["logits"]
            idx = logits.argmax(1) if target is None else torch.full((len(x),), target, device=x.device)
            model.zero_grad(set_to_none=True)
            logits.gather(1, idx[:, None]).sum().backward()
        a, g = acts["a"], acts["a"].grad
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1))
    finally:
        h.remove()
    cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return _normalise(cam.detach()), logits.detach()


@torch.no_grad()
def dino_cls_attention(model, x: torch.Tensor) -> torch.Tensor:
    """Head-averaged CLS->patch attention of the last DINOv2 block, upsampled to the input size."""
    vit = model.dino.vit
    attn_mod = vit.blocks[-1].attn
    captured = {}

    def pre_hook(_, args):
        captured["x"] = args[0]

    h = attn_mod.register_forward_pre_hook(pre_hook)
    try:
        model.eval()
        model(x)
    finally:
        h.remove()
    t = captured["x"].float()
    b, n, d = t.shape
    heads = attn_mod.num_heads
    qkv = attn_mod.qkv(t).reshape(b, n, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    attn = ((q * attn_mod.scale) @ k.transpose(-2, -1)).softmax(-1)
    skip = 1 + getattr(vit, "num_register_tokens", 0)
    cls = attn[:, :, 0, skip:].mean(1)
    side = int(cls.shape[-1] ** 0.5)
    amap = cls.reshape(b, 1, side, side)
    amap = F.interpolate(amap, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return _normalise(amap)


def fused_explanation(model, x: torch.Tensor) -> dict[str, np.ndarray]:
    cam, logits = gradcam_cnn(model, x)
    out = {"gradcam": cam.cpu().numpy(), "prob": torch.softmax(logits.float(), 1)[:, 1].cpu().numpy()}
    if getattr(model, "use_vit", False):
        att = dino_cls_attention(model, x)
        gate = model.gate_value
        w = float(gate.mean()) if gate is not None else 0.5
        out.update(attention=att.cpu().numpy(), fused=_normalise(w * att + (1 - w) * cam).cpu().numpy(),
                   gate=w)
    return out


def overlay(gray: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import matplotlib.cm as cm

    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32) / 255.0
    colour = cm.get_cmap("jet")(heat)[..., :3]
    return np.clip((1 - alpha) * rgb + alpha * colour, 0, 1)
