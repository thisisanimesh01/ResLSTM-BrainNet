# Methodology (RBN-04, RBN-05, RBN-08, RBN-10, RBN-12, RBN-13)

## 1. Leakage-Free Grouped Data Splitting
Because `dataset/Testing` shares 103 exact byte-identical files (and 362 combined duplicate groups) with `dataset/Training`, and both splits originate from the same 3-source Kaggle pool without patient identifiers, we construct a **new deterministic, duplicate-group-isolated 70% / 15% / 15% stratified split**:
1. Remove exact-pixel duplicates (`decoded_sha256`), retaining `6,597` unique-pixel images from `7,023` total files.
2. Group remaining images into `5,724` connected components (`group_id`) using exact, decoded-pixel, and pixel-verified near-duplicate edges.
3. Assign each `group_id` deterministically (`seed=42`) to `train` (`4,617`), `val` (`990`), or `test` (`990`) while preserving class proportions.
4. Assert zero `group_id`, `sha256`, and `decoded_sha256` overlap across all split pairs, and export SHA-256 checksums in `artifacts/splits/split_summary.json`.

> [!NOTE]
> **Patient-Level Independence**: Because source `.jpg` files lack verified patient IDs, patient-level independence cannot be guaranteed. This split is an **internal grouped holdout**, not external clinical validation.

## 2. Shared Preprocessing & Augmentation
- **Decoding**: `PIL.ImageOps.exif_transpose` + `.convert("RGB")` with explicit `CorruptedImageError` diagnostics.
- **Normalization**: Standard ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) for all ImageNet-pretrained models; `[0.5, 0.5, 0.5]` preserved exclusively for evaluating the legacy checkpoint `models/model_brain.pth`.
- **Augmentation (Training Only)**: Conservative MRI-safe transforms (`Resize(224, 224)`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(10°)`, `ColorJitter(brightness=0.1, contrast=0.1)`). Vertical flips are avoided to preserve superior-inferior orientation. Validation and test transforms are strictly deterministic (`Resize(224, 224)` + `ToTensor` + `Normalize`).

## 3. Training & Hardware Optimization (Apple M1 8 GB)
- **Device Selection**: Automatic `cuda` -> `mps` -> `cpu` selection with `num_workers=0` on macOS/MPS to prevent unified-memory duplication.
- **Two-Stage Transfer Learning**: Freeze ResNet50 backbone for `frozen_epochs=2` (`lr=3e-4` on head), then unfreeze with differential learning rates (`backbone_lr=5e-5`, `head_lr=3e-4`), `AdamW` (`weight_decay=1e-4`), `CosineAnnealingLR`, class-weighted `CrossEntropyLoss`, and validation-only `val_macro_f1` checkpoint selection.

## 4. Evaluation, Calibration & Grad-CAM
- **Evaluation**: Computed strictly once on the isolated `test.csv` split after model selection locks: accuracy, balanced accuracy, macro/weighted P/R/F1, per-class sensitivity/specificity, one-vs-rest ROC-AUC & PR-AUC (from probabilities), and 1,000-sample percentile bootstrap 95% CIs (assuming i.i.d. samples).
- **Calibration**: Scalar temperature scaling (`T > 0`) fitted by minimizing NLL on **validation logits only**, then evaluated on test logits via ECE (15 bins), NLL, multiclass Brier score, and selective-prediction abstention curves.
- **Explainability**: Corrected Grad-CAM using `register_full_backward_hook` on the last spatial convolutional block, resizing the normalized `[0, 1]` heatmap to the original image's `(width, height)` for exact overlay alignment.
