# Final Independent Research Audit (RBN-23)

**Project**: ResLSTM-BrainNet  
**Audited Branch**: `engineering/reslstm-brainnet-research-readiness`  
**Baseline Commit**: `b4ad2261c2723abfd37be729438c250767758862`  

---

## 1. Workstream Classification

| Workstream | Classification | Evidence & Verification Notes |
|---|---|---|
| RBN-01 Baseline Research Audit | **VERIFIED** | `docs/BASELINE_RESEARCH_AUDIT.md`; legacy checkpoint evaluated (`98.70%` on leaked `Testing/`); `scripts/evaluate.py` signature bug fixed. |
| RBN-02 Dataset Provenance & Governance | **VERIFIED** | `docs/DATASET_CARD.md`; mixed upstream licenses (`Figshare` CC BY 4.0, `SARTAJ`, `Br35H`) and missing patient IDs documented; `dataset/` ignored for new changes. |
| RBN-03 Dataset Integrity & Leakage Detection | **VERIFIED** | Confirmed `7,023` files, `6,726` unique SHA-256, `297` redundant copies, `79` exact cross-split groups, `103` test files matching train; two-stage near-dup check (`0` cross-class conflicts). |
| RBN-04 Leakage-Free Data Splitting | **VERIFIED** | Deterministic `4,617` / `990` / `990` split (`5,724` groups, `seed=42`) with zero group/SHA-256/decoded-pixel overlap and saved checksums. |
| RBN-05 Reproducible Data Pipeline | **VERIFIED** | Shared `transforms.py` and `dataset.py`; ImageNet normalization; MRI-safe training augmentations; `CorruptedImageError` handling. |
| RBN-06 Baseline Models | **VERIFIED** | Majority (`26.36%`), `LightweightCNN` (`85.66%`), `ResNet50Classifier` (`97.58%`), `LegacyModelBrain` (`97.07%`). |
| RBN-07 Improved ResLSTM-BrainNet | **VERIFIED** | `SpatialResLSTM` (`97.07%` test, `0.9814` val F1) and `SpatialResBiLSTM` (`96.57%` test) with verified `(B, 49, D)` spatial tokens. |
| RBN-08 Professional Training Pipeline | **VERIFIED** | YAML configs, `AdamW`, cosine LR, differential LR unfreezing, early stopping, resumable checkpoints, `experiment_metadata.json`. |
| RBN-09 Hardware-Aware Optimization | **VERIFIED** | Apple M1 (8 GB) MPS training & inference verified (`num_workers=0`, `batch_size=16`, safe CPU fallback). |
| RBN-10 Robust Model Evaluation | **VERIFIED** | Full metrics, confusion matrix totals (`990`), OVR sensitivity/specificity, probability-based ROC/PR-AUC, 1,000-sample bootstrap CIs. |
| RBN-11 Ablation & Statistical Analysis | **PARTIAL** | Paired McNemar tests (`p=0.4583`, `p=1.0000`) and full architectural ablations completed; multi-seed repeats deferred due to ~22-26 min/model M1 MPS runtime. |
| RBN-12 Confidence & Calibration | **VERIFIED** | Validation-only temperature scaling, ECE, NLL, Brier score, reliability diagrams, selective abstention (`99.01%` acc at `91.41%` coverage). |
| RBN-13 Explainable AI & Grad-CAM | **VERIFIED** | `register_full_backward_hook`, hook cleanup verified, aligned overlays across all 4 classes (correct & incorrect). |
| RBN-14 Generalization & Error Analysis | **PARTIAL** | Detailed error analysis (`glioma` vs `meningioma` = 58.6% of errors) & limitations documented; no external clinical cohort available locally. |
| RBN-15 Inference & Artifact Management | **VERIFIED** | `BrainMRIPredictor` with `weights_only=True`, JSON output, abstention, no weight download on inference. |
| RBN-16 Research Demonstration | **VERIFIED** | `app.py` Streamlit demo with clinical disclaimer, class probabilities, abstention, and Grad-CAM. |
| RBN-17 Automated Software Testing | **VERIFIED** | `12/12` `pytest` tests passing in CI-safe synthetic mode. |
| RBN-18 Repository & Dependency Hygiene | **VERIFIED** | `pyproject.toml`, `requirements.txt`, `.gitignore`, untracked `__pycache__`. |
| RBN-19 CI & Reproducibility | **VERIFIED** | `.github/workflows/ci.yml` (`ruff` + `pytest` + docs checks). |
| RBN-20 Model & Inference Benchmarking | **VERIFIED** | CPU vs MPS `bs=1` and `bs=16` latency/throughput measured (`76.8 img/s` MPS vs `4.9 img/s` CPU for `ResNet50Classifier` at `bs=16`). |
| RBN-21 Research Documentation | **VERIFIED** | All 13 required `docs/*.md` files and `readme.md` populated from verified artifacts. |
| RBN-22 Resume & Interview Readiness | **VERIFIED** | `docs/PLACEMENT_READINESS.md` with 6 role bullet sets and 32 project-specific Q&As. |

---

## 2. Independent Integrity & Honesty Sign-Off
- **Leaked vs Clean Accuracy**: The historical `98.70%` / `98.86%` accuracy on `dataset/Testing` is explicitly marked as affected by 103 exact overlapping test files. On the leakage-free `990`-sample test set, models achieve `96.57%–97.58%`.
- **Hybrid vs CNN-Only**: `ResNet50Classifier` (`97.58%`) outperformed `SpatialResLSTM` (`97.07%`) on the isolated test set (`p = 0.4583`), and this finding is reported honestly without forcing the hybrid model to be the winner.
- **Patient-Level Independence**: Explicitly marked **UNKNOWN** because source `.jpg` images lack patient identifiers.
- **Clinical Suitability**: Explicitly marked **NOT SUITABLE** for clinical diagnosis or treatment decisions.
