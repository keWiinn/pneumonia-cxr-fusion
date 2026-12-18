Ablations, same protocol as the comparison table.

| Model | Trainable | Acc | AUC | F1 | Sens | Spec | ECE |
|---|---|---|---|---|---|---|---|
| Full GCAF-Net | 5.12M | 0.912 | 0.987 | 0.934 | 0.997 | 0.769 | 0.135 |
| w/o cross-attention | 2.75M | 0.885 | 0.970 | 0.915 | 0.997 | 0.697 | 0.047 |
| w/o LoRA (frozen ViT) | 4.97M | 0.907 | 0.978 | 0.930 | 0.985 | 0.778 | 0.040 |
| w/o auxiliary head | 5.12M | 0.933 | 0.988 | 0.948 | 0.990 | 0.838 | 0.065 |
| w/o CLAHE | 5.12M | 0.944 | 0.989 | 0.957 | 0.997 | 0.855 | 0.046 |
