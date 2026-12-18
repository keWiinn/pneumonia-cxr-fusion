# Title

## Hybrid Deep Learning for Pneumonia Detection from Chest X-Ray Images using DINOv2-CNN Feature Fusion

---

## Authors Name, Institute Name, Email Address

- **Author Name:** Kevin Antony  
- **Institute Name:** [Netaji Subhas University of Technology]  


---

## Abstract

Pneumonia remains one of the most serious respiratory illnesses worldwide, and timely diagnosis is essential for reducing mortality and improving clinical outcomes. Chest radiography is the most commonly used imaging modality for early pneumonia assessment; however, manual interpretation may be challenging due to subtle visual patterns, high patient volume, and inter-observer variability. This project presents a hybrid deep learning framework for automated pneumonia detection from chest X-ray images by combining a pretrained DINOv2 visual transformer branch with a custom convolutional neural network (CNN) branch. The architecture is designed to jointly capture global semantic context and local texture details.

The proposed system is trained and evaluated on the Kaggle Chest X-Ray Pneumonia dataset. A class-balanced training strategy based on weighted random sampling is used to address data imbalance. Additional stabilization techniques include staged fine-tuning, mixed precision training, and Exponential Moving Average (EMA) model weights. Experimental outcomes demonstrate strong discriminative performance, with best validation ROC-AUC of approximately 0.998 and test accuracy, AUC, and F1-score of approximately 0.958, 0.990, and 0.967 respectively. The results indicate that transformer-CNN fusion provides a reliable and high-performing approach for binary pneumonia screening in chest radiographs.

---

## Introduction

Artificial intelligence in medical imaging has gained major relevance due to its ability to support clinical decisions with speed and consistency. Among thoracic diseases, pneumonia is particularly important because delayed diagnosis can cause rapid clinical deterioration, especially in elderly and immunocompromised populations. Chest X-ray interpretation requires significant expertise and may still be prone to uncertainty when visual signs are mild or overlapping with other pulmonary conditions.

Recent progress in deep learning has shown that automatic image classification systems can assist radiologists by acting as a second reader. Traditional CNNs are effective for local pattern extraction but may miss broader structural context. On the other hand, vision transformer models can encode long-range relationships and high-level semantic information. Motivated by this complementary behavior, this project combines both paradigms in a single fusion architecture to improve prediction quality.

---

## Introduction to Domain

Medical image analysis for chest radiography focuses on identifying pathological signatures such as infiltrates, opacities, and consolidations. In supervised deep learning, labeled X-ray datasets are used to train models that map image intensities to disease categories. The domain presents practical challenges:

- variability in acquisition quality and contrast,
- class imbalance between normal and pathological cases,
- presence of noise and imaging artifacts,
- requirement for high sensitivity in clinical screening tasks.

Reliable model design for this domain requires not only a strong architecture but also careful preprocessing, robust optimization, and clinically meaningful metrics beyond simple accuracy.

---

## Problem Description

The task is binary classification of chest X-ray images into:

- **Class 0:** NORMAL
- **Class 1:** PNEUMONIA

Given an input radiograph, the model must output the probability of pneumonia and convert it into class prediction using a threshold. The objective is to maximize overall discrimination while preserving class-wise performance, especially reducing false negatives for pneumonia-positive cases.

---

## Motivation/Objective

### Motivation

- Pneumonia burden is high in global healthcare.
- Manual interpretation workload is increasing.
- Early AI-assisted triage can support faster and more consistent assessment.

### Objective

To develop a professional-grade deep learning pipeline using DINOv2 + CNN fusion that:

- achieves high ROC-AUC and F1-score,
- handles class imbalance effectively,
- demonstrates stable training behavior and reproducible evaluation.

---

## Contributions

This work contributes the following:

1. A **hybrid DINOv2-CNN fusion architecture** (`DAViT_DL`) for chest X-ray classification.
2. A **two-stage training strategy** (frozen then unfrozen transformer branch) for better optimization.
3. Use of **WeightedRandomSampler** to mitigate class imbalance in training.
4. Integration of **EMA-based weight smoothing** and mixed precision for stable performance.
5. End-to-end evaluation with multiple metrics including confusion matrix and class-wise report.

---

## Paper Organization

This report is organized as follows:

- Section 1 introduces the problem and motivation.
- Section 2 reviews related literature and background concepts.
- Section 3 explains the proposed methodology, model, and training setup.
- Section 4 presents experiments, results, and observations.
- Section 5 concludes the study and outlines future work.

---

## Literature/Related Work

Deep learning for chest X-ray diagnosis has evolved from classical CNN-based systems to transformer-based and hybrid methods:

- **CNN family approaches** (e.g., VGG, ResNet, DenseNet) demonstrated effective baseline performance in thoracic disease classification through hierarchical local feature extraction.
- **Transfer learning in medical imaging** became standard due to limited labeled radiology datasets.
- **Vision transformers** introduced global attention and improved feature contextualization.
- **Hybrid fusion models** have recently gained interest because they combine the strengths of CNN locality and transformer globality.

In this context, the current project aligns with modern trends by fusing DINOv2 representations with a learnable CNN branch rather than relying on a single feature family.

---

## Background Study

### DINOv2

DINOv2 is a self-supervised visual representation model developed by Meta AI. It provides robust embeddings that transfer effectively across downstream visual tasks.

### CNN Feature Learning

CNNs are highly effective for learning local edge, texture, and region-level patterns, which are especially useful in medical radiographs where subtle localized abnormalities exist.

### Feature Fusion

Combining embeddings from multiple branches can improve representational diversity, often producing better class separation than single-branch architectures.

### Evaluation Metrics

For clinical binary classification, key metrics include:

- Accuracy (overall correctness),
- ROC-AUC (threshold-independent discrimination),
- F1-score (precision-recall balance),
- Confusion matrix and class-wise precision/recall.

---

## Methodology

The pipeline consists of data preparation, model design, training strategy, and final testing:

1. Load and preprocess chest X-ray images.
2. Build train/validation split from training data (90/10).
3. Train hybrid model with weighted sampling.
4. Save best checkpoint based on validation ROC-AUC.
5. Evaluate on test set using best EMA model.

---

## Approach

The approach follows a staged transfer-learning strategy:

- Initially freeze transformer parameters to warm up CNN/fusion head.
- Later unfreeze transformer with smaller learning rate for fine-tuning.
- Use EMA to smooth parameter updates and improve generalization.
- Store and visualize training curves (`loss`, `accuracy`, `AUC`, `F1`).

---

## Algorithm

### High-Level Algorithm

1. Initialize model (`DINOExtractor + CNN + Fusion + Classifier`).
2. Create weighted sampler from class frequencies.
3. For each epoch:
   - Train on mini-batches with mixed precision.
   - Update EMA shadow weights.
   - Compute validation probabilities and metrics.
   - Save best model when validation AUC improves.
4. After training:
   - Load best EMA checkpoint.
   - Compute test metrics and confusion matrix.

---

## Hardware/Software

### Software

- Python
- PyTorch
- TorchVision
- NumPy
- scikit-learn
- Matplotlib
- OpenCV
- pandas/seaborn (installed in notebook environment)

### Hardware

- GPU-enabled runtime preferred (notebook uses CUDA when available)
- Sufficient VRAM for batch size 24 and image size 224

---

## Result Analysis

### Best Validation Performance

- Best validation ROC-AUC: **0.9980**

### Test Set Performance

- Accuracy: **0.9583**
- ROC-AUC: **0.9900**
- F1-score: **0.9673**

### Confusion Matrix

- `[[214, 20], [6, 384]]`

Interpretation:

- True negatives (`NORMAL` correctly identified): 214
- False positives (`NORMAL` misclassified as pneumonia): 20
- False negatives (`PNEUMONIA` missed): 6
- True positives (`PNEUMONIA` correctly identified): 384

### Class-wise Report

- NORMAL: Precision 0.97, Recall 0.91, F1 0.94
- PNEUMONIA: Precision 0.95, Recall 0.98, F1 0.97
- Weighted average F1: 0.96

The model demonstrates strong sensitivity to pneumonia class and high overall discrimination.

---

## Experiment Setup

### Data

- Dataset: Kaggle Chest X-Ray Pneumonia
- Classes: NORMAL, PNEUMONIA
- Train/Val/Test counts observed:
  - Train: 4695
  - Val: 521
  - Test: 624

### Training Hyperparameters

- Image size: 224
- Batch size: 24
- Epochs: 30
- Freeze epochs: 5
- Learning rates:
  - Head branch: `3e-5`
  - DINO branch after unfreeze: `1e-6`
- Optimizer: AdamW
- EMA decay: 0.999

### Data Augmentation / Normalization

- Resize + random resized crop
- Random horizontal flip
- Random rotation
- Color jitter
- ImageNet normalization

---

## Comparisons/Result Graphs

The notebook includes generated plots for:

- Training and validation loss curve
- Validation accuracy curve
- Validation ROC-AUC curve
- Validation F1 curve
- ROC curve (test)
- Precision-recall curve (test)
- Confusion matrix heatmap

Compared with standard single-branch baselines commonly reported in literature, the hybrid fusion structure is expected to improve robustness by combining complementary feature spaces. A direct baseline table can be added in future notebook versions for explicit quantitative comparison.

---

## Observation/Inferences

1. The model converges steadily and reaches very high validation AUC.
2. Weighted sampling effectively addresses imbalance in training data.
3. False negatives are relatively low (6), indicating good pneumonia sensitivity.
4. Hybrid ViT+CNN fusion appears beneficial for chest X-ray discrimination.
5. EMA checkpointing improves confidence in final test evaluation stability.

---

## Conclusion and Future Work

This project successfully demonstrates a professional deep learning workflow for pneumonia detection from chest X-ray images. The proposed DINOv2-CNN fusion model achieves strong performance on both validation and test sets, with high AUC and F1-score. The architecture, imbalance-aware sampling, and staged optimization collectively provide a robust classification pipeline suitable for academic demonstration and potential clinical-support research.

### Future Work

- Add explicit baseline comparisons (CNN-only, ViT-only, fusion variants).
- Perform k-fold cross-validation for stronger statistical confidence.
- Extend from binary to multi-pathology chest X-ray classification.
- Integrate explainability methods (Grad-CAM / attention visualization).
- Test external datasets for domain generalization.

---

## References

1. Kaggle Dataset: Paul Mooney, *Chest X-Ray Images (Pneumonia)*.  
   https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

2. Oquab, M. et al., *DINOv2: Learning Robust Visual Features without Supervision*, Meta AI.

3. Paszke, A. et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*.

4. He, K. et al., *Deep Residual Learning for Image Recognition* (for CNN background context).

5. Dosovitskiy, A. et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*.
