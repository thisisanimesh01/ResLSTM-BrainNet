# Experiment Results (Leakage-Free Evaluation, `N=990` Test Set)

All experiments below were trained on the identical deterministic, duplicate-group-isolated split (`4,617` train / `990` val / `990` test, `seed=42`) on Apple Silicon M1 (8 GB RAM, MPS) with validation-only model selection (`val_macro_f1`) and ImageNet normalization (except majority baseline).

---

## 1. Main Model Comparison

| Exp ID | Model | Params | Val Macro F1 | Test Acc (95% CI) | Bal Acc | Test Macro F1 (95% CI) | Macro ROC-AUC | Duration (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `exp01` | Majority-Class (`pituitary`) | 0 | — | 26.36% (23.74–29.19) | 25.00% | 0.1043 (0.0959–0.1130) | 0.5000 | — |
| `exp02` | `LightweightCNN` (Scratch) | 389,060 | 0.8919 | 85.66% (83.54–87.88) | 85.34% | 0.8548 (0.8336–0.8763) | 0.9687 | 525.46 |
| `exp03` | `ResNet50Classifier` (GAP) | 23,516,228 | 0.9731 | **97.58%** (96.67–98.48) | **97.48%** | **0.9753** (0.9650–0.9846) | **0.9992** | 1554.38 |
| `exp04` | `LegacyModelBrain` (`seq_len=1`) | 25,872,964 | 0.9685 | 97.07% (95.86–98.08) | 96.93% | 0.9699 (0.9576–0.9802) | 0.9990 | 1325.70 |
| `exp05` | `SpatialResLSTM` (`seq_len=49`) | 24,243,268 | **0.9814** | 97.07% (96.06–98.08) | 96.97% | 0.9698 (0.9596–0.9807) | 0.9978 | 1291.97 |
| `exp06` | `SpatialResBiLSTM` (`seq_len=49`) | 24,441,412 | 0.9689 | 96.57% (95.45–97.68) | 96.45% | 0.9645 (0.9536–0.9758) | 0.9979 | 1598.97 |

> [!NOTE]
> **Historical Baseline Comparison**: The legacy checkpoint `models/model_brain.pth` achieved **98.70%** on the leaked `dataset/Testing` folder (which shares 103 exact files with `dataset/Training`). Under leakage-free evaluation, test accuracies fall honestly into the **96.57%–97.58%** range.

## 2. Per-Class Test Metrics (`exp03_resnet50_cnn` vs `exp05_spatial_reslstm`)

| Class (Support) | `ResNet50Classifier` P / R / F1 | `ResNet50Classifier` Sens / Spec | `SpatialResLSTM` P / R / F1 | `SpatialResLSTM` Sens / Spec |
|---|---|---|---|---|
| `glioma` (243) | 0.9874 / 0.9712 / 0.9793 | 0.9712 / 0.9960 | 0.9747 / 0.9506 / 0.9625 | 0.9506 / 0.9920 |
| `meningioma` (230) | 0.9688 / 0.9435 / 0.9559 | 0.9435 / 0.9908 | 0.9397 / 0.9478 / 0.9437 | 0.9478 / 0.9816 |
| `notumor` (256) | 0.9922 / 0.9883 / 0.9902 | 0.9883 / 0.9973 | 0.9921 / 0.9844 / 0.9882 | 0.9844 / 0.9973 |
| `pituitary` (261) | 0.9559 / 0.9962 / 0.9756 | 0.9962 / 0.9835 | 0.9738 / 0.9962 / 0.9848 | 0.9962 / 0.9904 |

## 3. Confusion Matrices (`[glioma, meningioma, notumor, pituitary]`)
- **`exp03_resnet50_cnn`**: `[[236, 6, 0, 1], [3, 217, 2, 8], [0, 0, 253, 3], [0, 1, 0, 260]]` (24 errors / 990)
- **`exp04_legacy_reslstm`**: `[[235, 6, 0, 2], [6, 212, 3, 9], [0, 0, 255, 1], [1, 0, 1, 259]]` (29 errors / 990)
- **`exp05_spatial_reslstm`**: `[[231, 11, 0, 1], [6, 218, 2, 4], [0, 2, 252, 2], [0, 1, 0, 260]]` (29 errors / 990)
- **`exp06_spatial_resbilstm`**: `[[222, 18, 0, 3], [3, 219, 1, 7], [0, 1, 255, 0], [0, 1, 0, 260]]` (34 errors / 990)

## 4. Confidence Calibration & Selective Abstention (`N=990`)
| Model | Val-Fitted `T` | Uncal ECE / NLL / Brier | Cal ECE / NLL / Brier |
|---|---:|---|---|
| `exp02_lightweight_cnn` | 0.7629 | 0.0413 / 0.3727 / 0.2053 | 0.0336 / 0.3669 / 0.2050 |
| `exp03_resnet50_cnn` | 1.0292 | 0.0061 / 0.0620 / 0.0343 | 0.0119 / 0.0626 / 0.0343 |
| `exp04_legacy_reslstm` | 1.1346 | 0.0101 / 0.0786 / 0.0440 | 0.0172 / 0.0799 / 0.0434 |
| `exp05_spatial_reslstm` | 0.8991 | 0.0073 / 0.0930 / 0.0481 | 0.0095 / 0.0936 / 0.0480 |
| `exp06_spatial_resbilstm` | 1.0205 | 0.0184 / 0.1027 / 0.0558 | 0.0207 / 0.1024 / 0.0557 |

- **Selective Prediction (`exp05_spatial_reslstm`, calibrated)**:
  - Threshold `0.50`: `99.80%` coverage (`988/990`), `97.17%` accuracy
  - Threshold `0.70`: `96.46%` coverage (`955/990`), `98.22%` accuracy
  - Threshold `0.90`: `91.41%` coverage (`905/990`), `99.01%` accuracy
  - Threshold `0.95`: `89.39%` coverage (`885/990`), `99.21%` accuracy
