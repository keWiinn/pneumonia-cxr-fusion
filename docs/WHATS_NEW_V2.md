# What changed this semester (v1 → v2)

**Question:** *What additional modifications were made to the complete
architecture of the CV project, or what novelty was added to the overall working
pipeline, in the current semester?*

**Short answer:** we audited the semester 6 system, found that its evaluation
was optimistic because of patient leakage, and rebuilt both the model and the
pipeline. The new architecture is **GCAF-Net**: a LoRA-adapted, multi-layer
DINOv2 encoder and a residual-SE CNN that exchange information through
bidirectional cross-attention and are combined by a learned gate, plus an
auxiliary bacterial/viral head. The new pipeline is leakage-free, picks its
operating point on validation data, estimates uncertainty and refers uncertain
cases to a radiologist, and explains predictions from both branches. Every
model, the old one included, was re-trained under the same honest protocol.

---

## 1. Architecture changes

| Component | v1 (semester 6) | v2 (this semester) | Why |
|---|---|---|---|
| ViT features | DINOv2 CLS vector only (384-d) | CLS **plus all 256 patch tokens** from the **last 4 blocks**, combined with learned softmax weights | Keeps spatial evidence and mid-level features |
| Backbone adaptation | Frozen for 5 epochs, then **all 22M weights** fine-tuned at lr 1e-6 | Backbone frozen; **LoRA (rank 8) on every qkv projection** | 4.4× fewer trainable parameters; no catastrophic drift |
| CNN branch | 3 plain double-conv blocks → one pooled 128-d vector | **Residual blocks with squeeze-and-excitation**, keeps a **28×28 token map** | The branch can take part in attention |
| Fusion | `concat(vit, cnn)` → MLP | **Bidirectional cross-attention** (ViT ↔ CNN tokens) → **per-channel gate** `z·g + (1−z)·l` | Branches interact before pooling; the gate shows which branch the model relies on |
| Heads | 2-way classifier | 2-way head **+ auxiliary 3-way head** (normal / bacterial / viral), loss weight 0.3 | Multi-task signal at no labelling cost (labels come from file names) |
| Regularisation | dropout 0.3 | LayerNorm, dropout 0.3, label smoothing 0.05, weight decay 0.05, gradient clipping | Stability on a small dataset |

Code: `cxrfusion/models/` (`dino.py`, `cnn.py`, `fusion.py`, `gcaf.py`);
the v1 model is kept unchanged in `baseline_v1.py` as the reference baseline.

## 2. Pipeline changes

| Stage | v1 | v2 |
|---|---|---|
| Validation split | Random over **images**: **327 of 522 validation images (62.6%) came from patients also present in training** | Split over **patients** (IDs parsed from file names): zero overlap |
| Preprocessing | Paper described CLAHE; code never applied it | CLAHE implemented and **ablated**; it turned out to hurt under the test shift, so the recommended model uses raw input |
| Data loading | Re-decodes full-size JPEGs every epoch | Decoded once into memory-mapped 256×256 arrays |
| Optimiser schedule | Constant lr | AdamW, 1-epoch warm-up + cosine decay |
| Checkpoint selection | Chosen by the **raw** model's val AUC, but **EMA** weights saved and tested | EMA weights used consistently for validation, selection and testing |
| Decision threshold | Fixed 0.5 | Flip TTA + temperature scaling + **Youden threshold fitted on validation** |
| Uncertainty | None | **MC dropout** (30 passes) → entropy → **refer the most uncertain cases** |
| Explainability | Grad-CAM on the small CNN branch only | Grad-CAM (CNN) + **DINOv2 CLS attention** + **gate-weighted fused map** |
| Evaluation | Single run on a leaky split, test at 0.5 | Baselines and ablations re-trained on the same split; bootstrap 95% CIs; exact McNemar tests; ECE / Brier |
| Code | One notebook; model class copy-pasted 5×; Kaggle key in outputs | Python package, YAML configs, CLI scripts, unit tests, reproducible tables and figures |

## 3. Results (official test set, 624 images, leakage-free split)

| Model | Trainable params | Acc | AUC | Sens | Spec | Missed pneumonia |
|---|---|---|---|---|---|---|
| v1 as reported last semester (leaky split) | 22.7M | 0.958 | 0.990 | 0.985 | 0.915 | 6 |
| v1 re-trained honestly, original 0.5 threshold | 22.7M | 0.941 | 0.989 | 0.995 | 0.850 | 2 |
| v1 re-trained + v2 inference stage | 22.7M | 0.950 | 0.990 | 0.992 | 0.880 | 3 |
| **GCAF-Net (v2, raw input)** | **5.1M** | 0.944 | 0.989 | **0.997** | 0.855 | **1** |

- GCAF-Net and the re-trained v1 are **statistically tied** (McNemar p = 0.42).
  GCAF-Net gets there with **4.4× fewer trainable parameters**, misses fewer
  pneumonia cases, and adds the outputs below.
- **Uncertainty referral:** deferring the 10% most uncertain cases raises
  accuracy on the remaining 90% from 0.941 to 0.966; deferring 20% raises it
  to 0.980.
- **Subtype head:** bacterial vs viral AUC 0.959; 3-class accuracy 0.886.
- **Honest negatives** (reported in the paper):
  - CLAHE hurt specificity under the test-set shift: 0.769 vs 0.855 without it.
  - Temperature scaling fitted on validation data did not improve test
    calibration.
  - The no-CLAHE variant was chosen after seeing the test ablation.

Full tables: `results/tables/`. All numbers: `results/summary.json`.
Paper: `paper/main.pdf`.

## 4. One-paragraph version for a viva

> In semester 6 we fused a DINOv2 transformer with a small CNN by
> concatenation and reported 95.8% accuracy. This semester we first audited
> the pipeline and found that 63% of our validation images came from
> patients who were also in training, so model selection was optimistic. We
> fixed that with patient-level splitting and redesigned the model as
> GCAF-Net. DINOv2 is adapted with LoRA instead of full fine-tuning, so 4.4×
> fewer weights are trained, and features come from its last four layers.
> The CNN keeps a spatial token map, and the two branches talk to each other
> through bidirectional cross-attention before a learned gate fuses them. An
> auxiliary head predicts bacterial vs viral pneumonia. The inference
> pipeline gained test-time augmentation, a validation-tuned threshold, Monte
> Carlo dropout uncertainty that refers doubtful cases to a radiologist
> (accuracy on the remaining cases rises to 98% when 20% are referred), and
> explanations from both branches. Re-evaluated honestly, the new model
> matches the old one's accuracy with far fewer trained parameters and
> higher sensitivity, and our ablations showed that CLAHE, which the old
> paper described, actually hurts under the test-set shift.
