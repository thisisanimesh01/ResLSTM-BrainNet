# Model Card: ResLSTM-BrainNet

## 1. Model Details
- **Project**: ResLSTM-BrainNet (`v0.2.0`)
- **Architectures**:
  - `ResNet50Classifier` (`23,516,228` params): ResNet50 + Global Average Pooling + Dropout(0.3) + Linear(4)
  - `SpatialResLSTM` (`24,243,268` params): ResNet50 (`7x7` spatial map) + `1x1` Conv(256) + PosEmbed + 1L LSTM(128) + Mean Pool + Linear(4)
  - `SpatialResBiLSTM` (`24,441,412` params): Bidirectional variant of `SpatialResLSTM`
  - `LegacyModelBrain` (`25,872,964` params): Historical ResNet50 + GAP + `seq_len=1` 2L LSTM(256)
- **Task**: 4-class 2D brain MRI slice classification (`glioma`, `meningioma`, `notumor`, `pituitary`)
- **Framework**: PyTorch `2.8.0` (`torchvision 0.23.0`), trained on Apple Silicon M1 MPS

## 2. Intended Use & Out-of-Scope Use
- **Intended Use**: Academic research, deep learning engineering benchmarking, and educational demonstration (`app.py`).
- **Out-of-Scope / Prohibited Use**: Clinical diagnosis, patient triage, treatment planning, or automated medical decision-making.

## 3. Training & Evaluation Data
- **Cleaned Internal Split**: `4,617` train / `990` val / `990` test unique-pixel `.jpg` images (`6,597` total after removing 426 exact/decoded-pixel duplicates from 7,023 files), isolated by `5,724` duplicate groups (`seed=42`).
- **Limitation**: No verified patient IDs exist in the source `.jpg` images; patient-level independence cannot be guaranteed.

## 4. Quantitative Performance (Isolated Test Set, `N=990`)
- **Best Test Accuracy / Macro F1**: `ResNet50Classifier` (`97.58%` accuracy, `0.9753` Macro F1, `0.9992` Macro ROC-AUC)
- **Spatial-Token LSTM (`SpatialResLSTM`)**: `97.07%` accuracy, `0.9698` Macro F1 (`0.9814` Val Macro F1), `0.9978` Macro ROC-AUC
- **Calibration (`SpatialResLSTM`)**: Uncalibrated ECE `0.0073` (NLL `0.0930`, Brier `0.0481`); Temperature-scaled (`T=0.8991` fitted on validation) ECE `0.0095`. At abstention threshold `0.90`, selective accuracy rises to `99.01%` at `91.41%` coverage.

## 5. Ethical & Safety Caveats
- Softmax probabilities are **not** medically validated diagnostic certainty.
- Grad-CAM overlays reflect coarse (`7x7` upsampled) feature attribution, not true tumor segmentation.
