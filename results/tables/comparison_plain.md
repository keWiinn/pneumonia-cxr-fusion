Test set, single pass, threshold 0.5 (v1 protocol).

| Model | Trainable | Acc | AUC | F1 | Sens | Spec | ECE |
|---|---|---|---|---|---|---|---|
| CNN branch only | 2.31M | 0.910 | 0.970 | 0.932 | 0.987 | 0.782 | 0.038 |
| DINOv2-LoRA only | 0.15M | 0.926 | 0.966 | 0.944 | 0.995 | 0.812 | 0.050 |
| v1 DINOv2+CNN concat | 22.71M | 0.941 | 0.989 | 0.954 | 0.995 | 0.850 | 0.040 |
| GCAF-Net, CLAHE input | 5.12M | 0.827 | 0.986 | 0.878 | 0.997 | 0.543 | 0.102 |
| GCAF-Net, raw input | 5.12M | 0.941 | 0.988 | 0.955 | 0.997 | 0.846 | 0.038 |
