# GCAF-Net: Pneumonia Detection from Chest X-Rays

Leakage-free, calibrated and uncertainty-aware pneumonia detection with a
**gated cross-attention fusion** of a LoRA-adapted **DINOv2** transformer and a
residual-SE **CNN**.

This repository holds the second phase of our computer-vision project at NSUT.
Semester 6 built a DINOv2 + CNN concatenation model (kept in [`legacy/`](legacy)).
Semester 7 audited that system, fixed its evaluation and redesigned both the
architecture and the pipeline. For a summary of what changed and why, see
**[docs/WHATS_NEW_V2.md](docs/WHATS_NEW_V2.md)**.

![architecture](paper/figures/architecture.png)

## Highlights

- **Patient-level split.** The v1 validation split shared patients with
  training for 62.6% of its images. v2 splits by patient ID.
- **GCAF-Net.** DINOv2 ViT-S/14 with LoRA (rank 8) and learned aggregation of
  its last four blocks; a residual squeeze-and-excitation CNN with a 28×28 token
  map; bidirectional cross-attention between the two token sets; a per-channel
  fusion gate; and an auxiliary normal / bacterial / viral head.
- **Reliability-aware inference.** Flip TTA, a decision threshold tuned on
  validation, temperature scaling, and MC-dropout uncertainty that refers
  doubtful cases to a radiologist.
- **Dual-branch explanations.** CNN Grad-CAM, DINOv2 CLS attention, and a
  gate-weighted fusion of the two.
- **Controlled study.** Every baseline and ablation is re-trained on the same
  split, with bootstrap CIs and McNemar tests. Every number in the paper is
  produced by scripts in this repository.

## Results

Official Kaggle test set (624 images). All models were trained on the same
patient-level split and evaluated with the same inference stage.

| Model | Trainable | Acc | AUC | F1 | Sens | Spec |
|---|---|---|---|---|---|---|
| CNN branch only | 2.3M | 0.918 | 0.967 | 0.938 | 0.985 | 0.808 |
| v1 (semester 6), re-trained | 22.7M | 0.950 | 0.989 | 0.961 | 0.992 | 0.880 |
| GCAF-Net, CLAHE input | 5.1M | 0.912 | 0.987 | 0.934 | 0.997 | 0.769 |
| **GCAF-Net, raw input** | **5.1M** | 0.944 | 0.989 | 0.957 | **0.997** | 0.855 |

GCAF-Net matches v1 (McNemar p = 0.42) with 4.4× fewer trainable parameters
and one missed pneumonia instead of three. Referring the 20% most uncertain
cases raises accuracy on the remaining cases to 0.980. The auxiliary head
separates bacterial from viral pneumonia with an AUC of 0.959. The full
ablation table is in [`results/tables/`](results/tables) and discussed in the
paper. Note that the raw-input configuration was chosen after the CLAHE
ablation; see the paper's limitations section.

## Repository layout

```
cxrfusion/          library: data, models, training engine, metrics, explanations
  models/           gcaf.py (v2), baseline_v1.py (v1), dino.py (LoRA), cnn.py, fusion.py
configs/            YAML configs: v2 model, v1 baseline, ablations
scripts/            prepare_data, train, analyze, explain, predict, draw_architecture, run_all
tests/              unit tests (stub ViT; no dataset or download needed)
results/            summary.json and generated tables
paper/              IEEE-format paper (main.tex, main.pdf), figures, generated macros
docs/               WHATS_NEW_V2.md (changes since v1), USAGE.md
legacy/             semester 6 notebook (outputs cleared), training script and report
```

## Quick start

```bash
pip install -r requirements.txt
python -c "import kagglehub; print(kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia'))"
python scripts/prepare_data.py --src <path>/chest_xray --out data/cache
python scripts/train.py --config configs/ablations/no_clahe.yaml   # recommended model
python scripts/predict.py --run runs/no_clahe --image xray.jpeg --save overlay.png
```

See [docs/USAGE.md](docs/USAGE.md) for the full reproduction steps, tests and
building the paper.

## Authors

Kevin Antony, Sanav Philip Mathew, Rishabh Jaini. Department of Computer
Science and Engineering, Netaji Subhas University of Technology, New Delhi.

## Acknowledgements

Dataset: Kermany et al., *Cell* 2018, via Kaggle (`paultimothymooney/chest-xray-pneumonia`).
Backbone: DINOv2 (Meta AI). Related work: DAViT (Fu et al., IEEE Access 2025).

## License

MIT. See [LICENSE](LICENSE).
