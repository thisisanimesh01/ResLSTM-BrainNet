# Ablation & Statistical Analysis (RBN-11)

## 1. Architectural Ablation Findings
Under identical leakage-free splits (`4,617` train / `990` val / `990` test), ImageNet normalization, MRI-safe augmentations, and 5-epoch two-stage transfer learning (`2` frozen + `3` fine-tuned):

1. **Pretrained ResNet50 vs Scratch CNN**:
   - `LightweightCNN` (`389k` params): `85.66%` test accuracy (`0.8548` Macro F1).
   - `ResNet50Classifier` (`23.5M` params): `97.58%` test accuracy (`0.9753` Macro F1).
   - Transfer learning improves test accuracy by **+11.92 percentage points**.
2. **CNN-Only (`ResNet50Classifier`) vs Legacy Single-Step LSTM (`LegacyModelBrain`)**:
   - `ResNet50Classifier`: `97.58%` test accuracy (`0.9753` F1).
   - `LegacyModelBrain` (`seq_len=1`): `97.07%` test accuracy (`0.9699` F1), with `2.36M` extra parameters.
   - Adding a single-step LSTM over a pooled vector does **not** improve test generalization.
3. **Single-Step LSTM vs Spatial-Token LSTM (`SpatialResLSTM`, `seq_len=49`)**:
   - On validation, `SpatialResLSTM` achieved the highest Macro F1 (**0.9814** vs `0.9685` for `LegacyModelBrain` and `0.9731` for `ResNet50Classifier`).
   - On the isolated test set, `SpatialResLSTM` and `LegacyModelBrain` both achieved `97.07%` accuracy (`0.9698` vs `0.9699` F1).
4. **Unidirectional vs Bidirectional Spatial-Token LSTM**:
   - `SpatialResLSTM` (`97.07%` test acc, `0.9698` F1) outperformed `SpatialResBiLSTM` (`96.57%` test acc, `0.9645` F1) within the 5-epoch budget.

## 2. Paired Statistical Comparison (Exact McNemar Test, `N=990`)
- **`ResNet50Classifier` vs `SpatialResLSTM`**: Discordant pairs `n10 = 17` (`ResNet50` right, `SpatialResLSTM` wrong), `n01 = 12` (`SpatialResLSTM` right, `ResNet50` wrong), exact two-sided binomial `p = 0.4583`.
- **`LegacyModelBrain` vs `SpatialResLSTM`**: Discordant pairs `n10 = 15`, `n01 = 15`, exact two-sided binomial `p = 1.0000`.

## 3. Honest Scientific Conclusion
On 2D single-slice brain MRI classification with a 5-epoch M1-feasible training budget, **the simpler `ResNet50Classifier` (GAP + Dropout + Linear) achieves the highest test accuracy (`97.58%`) and lowest NLL (`0.0620`)**, and the difference between `ResNet50Classifier` and `SpatialResLSTM` (`97.07%`) is **not statistically significant** (`p = 0.4583`, overlapping 95% bootstrap CIs). Replacing `seq_len=1` with `49` spatial tokens makes the LSTM architecturally sound and improves validation Macro F1 (`0.9814`), but an LSTM over flattened 2D patches is not inherently superior to global average pooling on single-slice MRI classification.
