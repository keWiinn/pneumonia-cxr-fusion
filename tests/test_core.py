"""Fast checks that do not need the dataset or the DINOv2 download.

A tiny ViT stub mimics the parts of the DINOv2 hub interface the code relies on.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxrfusion.data import Record, parse_filename, patient_split  # noqa: E402
from cxrfusion.explain import fused_explanation  # noqa: E402
from cxrfusion.metrics import (classification_metrics, expected_calibration_error, fit_temperature,  # noqa: E402
                               mcnemar_exact, softmax_pos)
from cxrfusion.models import FusionV1, GCAFNet  # noqa: E402
from cxrfusion.models.dino import LoRALinear  # noqa: E402


class _Attn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.num_heads, self.scale = heads, (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
        a = ((q * self.scale) @ k.transpose(-2, -1)).softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(b, n, d))


class _Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = _Attn(dim, heads)

    def forward(self, x):
        return x + self.attn(self.norm(x))


class TinyViT(nn.Module):
    def __init__(self, dim=384, depth=4, heads=6, patch=14):
        super().__init__()
        self.embed_dim, self.patch_size = dim, patch
        self.patch = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)

    def get_intermediate_layers(self, x, n, return_class_token, norm):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1)
        outs = []
        for blk in self.blocks:
            t = blk(t)
            outs.append(t)
        outs = [self.norm(o) for o in outs[-n:]]
        return tuple((o[:, 1:], o[:, 0]) for o in outs)

    def forward(self, x):
        return self.get_intermediate_layers(x, 1, True, True)[0][1]


def test_parse_filename():
    assert parse_filename("person1_bacteria_1.jpeg") == ("person1", 1)
    assert parse_filename("person1003_virus_1685.jpeg") == ("person1003", 2)
    assert parse_filename("IM-0115-0001.jpeg") == ("IM-0115", 0)
    assert parse_filename("NORMAL2-IM-1427-0001.jpeg") == ("NORMAL2-IM-1427", 0)
    with pytest.raises(ValueError):
        parse_filename("random.jpeg")


def test_patient_split_has_no_overlap():
    recs = [Record(f"p{i}_{j}", i % 2, 1 + (i % 2), f"p{i}") for i in range(60) for j in range(1 + i % 4)]
    tr, va = patient_split(recs, 0.2, seed=0)
    assert not ({r.patient for r in tr} & {r.patient for r in va})
    assert len(tr) + len(va) == len(recs)
    assert 0.1 < len(va) / len(recs) < 0.35


def test_lora_starts_as_identity():
    base = nn.Linear(16, 48)
    lora = LoRALinear(base, rank=4)
    x = torch.randn(3, 16)
    assert torch.allclose(lora(x), base(x))
    assert not base.weight.requires_grad and lora.lora_a.weight.requires_grad


@pytest.mark.parametrize("branches,fusion", [("both", "xattn_gate"), ("both", "gate"), ("both", "xattn_concat"),
                                             ("vit", "xattn_gate"), ("cnn", "xattn_gate")])
def test_gcaf_forward_backward(branches, fusion):
    m = GCAFNet(branches=branches, fusion=fusion, n_layers=2, backbone=TinyViT() if branches != "cnn" else None)
    out = m(torch.randn(2, 3, 224, 224))
    assert out["logits"].shape == (2, 2) and out["aux_logits"].shape == (2, 3)
    out["logits"].sum().backward()


def test_only_lora_and_head_are_trainable():
    m = GCAFNet(backbone=TinyViT(), n_layers=2)
    trainable_backbone = [n for n, p in m.dino.named_parameters() if p.requires_grad]
    assert trainable_backbone and all("lora_" in n for n in trainable_backbone)


def test_v1_matches_original_state_dict_keys():
    keys = set(FusionV1(backbone=TinyViT()).state_dict())
    for k in ("cnn.0.net.0.weight", "cnn_fc.weight", "fuse.0.weight", "classifier.weight"):
        assert k in keys


def test_explanations_shapes():
    m = GCAFNet(backbone=TinyViT(), n_layers=2)
    e = fused_explanation(m, torch.randn(1, 3, 224, 224))
    for k in ("gradcam", "attention", "fused"):
        assert e[k].shape == (1, 224, 224)
        assert 0.0 <= e[k].min() and e[k].max() <= 1.0 + 1e-6


def test_metrics_and_calibration():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    logits = np.stack([np.zeros(400), (y * 2 - 1) * 4.0 + rng.normal(0, 2, 400)], 1)
    m = classification_metrics(y, softmax_pos(logits))
    assert 0.8 < m["auc"] <= 1.0 and sum(map(sum, m["confusion"])) == 400
    t = fit_temperature(logits, y)
    assert t > 0
    assert expected_calibration_error(y, softmax_pos(logits, t)) <= expected_calibration_error(y, softmax_pos(logits)) + 1e-6
    r = mcnemar_exact(y, y.copy(), 1 - y)
    assert r["a_only_correct"] == 400 and r["p_value"] < 1e-6
