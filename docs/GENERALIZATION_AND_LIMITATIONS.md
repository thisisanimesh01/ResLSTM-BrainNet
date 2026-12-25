# Generalization, Error Analysis & Limitations (RBN-14)

## 1. Error Analysis (`exp05_spatial_reslstm`, 29 Errors / 990 Test Samples)
- **Most Frequent Confusion Pairs**:
  1. `glioma` predicted as `meningioma`: **11**
  2. `meningioma` predicted as `glioma`: **6**
  3. `meningioma` predicted as `pituitary`: **4**
  4. `meningioma` predicted as `notumor`: **2**
  5. `notumor` predicted as `meningioma` / `pituitary`: **2** each
- **`glioma` vs `meningioma` accounts for 17 of 29 errors (58.6%)**, reflecting overlapping visual appearance in 2D slices without 3D anatomical context or clinical history.
- **High-Confidence Errors**: `Training/meningioma/Tr-me_0594.jpg` predicted `notumor` (confidence `0.9896`); `Training/meningioma/Tr-me_0308.jpg` predicted `pituitary` (confidence `0.9883`).
- **Low-Confidence Correct Predictions**: `Training/notumor/Tr-no_0093.jpg` (`0.4256`), `Training/meningioma/Tr-me_0496.jpg` (`0.4978`). Confidence-threshold abstention (`>= 0.90`) filters out most ambiguous cases, raising selective accuracy to `99.01%`.

## 2. Grad-CAM Attribution Validation
- Corrected `GradCAM` (`register_full_backward_hook`) generated aligned overlays for 1 correct and 1 incorrect test prediction across all 4 classes (`artifacts/gradcam/`), with verified non-zero gradient norms (`0.228`–`1.423`) and `(1, 2048, 7, 7)` activation maps.
- **Limitation**: Without ground-truth tumor segmentation masks, Grad-CAM cannot be quantitatively evaluated for tumor localization accuracy.

## 3. Generalization & Provenance Limitations
1. **No Patient-Level Independence Guarantee**: Source `.jpg` images lack patient IDs; multiple slices from the same patient may appear across splits.
2. **No External Clinical Validation**: All splits come from the same 3-source Kaggle pool (`Figshare`, `SARTAJ`, `Br35H`). No external hospital or prospective MRI cohort was evaluated.
3. **Acquisition Shortcuts**: Heterogeneous image dimensions (`512x512`, `225x225`, etc.) and large black borders (`border_dark_frac_mean = 0.8764`) across upstream sources may allow models to exploit non-pathological source cues.
4. **2D Lossy JPEG Inputs**: Lossy `.jpg` slices lack 3D spatial continuity, Hounsfield/signal intensity calibration, and MRI sequence metadata (`T1`/`T1c`/`T2`/`FLAIR`).
5. **Single-Seed Primary Comparison**: Multi-seed repeats across 3 seeds were deferred due to ~22-26 min per 5-epoch ResNet50 run on 8 GB Apple M1 MPS; McNemar paired tests and 1,000-sample bootstrap CIs are reported for the `seed=42` test set.
