Test set, flip-TTA, temperature-scaled, validation threshold.

| Model | Trainable | Acc | AUC | F1 | Sens | Spec | ECE |
|---|---|---|---|---|---|---|---|
| CNN branch only | 2.31M | 0.918 | 0.967 | 0.938 | 0.985 | 0.808 | 0.057 |
| DINOv2-LoRA only | 0.15M | 0.904 | 0.968 | 0.928 | 0.995 | 0.752 | 0.055 |
| v1 DINOv2+CNN concat | 22.71M | 0.950 | 0.989 | 0.961 | 0.992 | 0.880 | 0.032 |
| GCAF-Net, CLAHE input | 5.12M | 0.912 | 0.987 | 0.934 | 0.997 | 0.769 | 0.135 |
| GCAF-Net, raw input | 5.12M | 0.944 | 0.989 | 0.957 | 0.997 | 0.855 | 0.046 |
