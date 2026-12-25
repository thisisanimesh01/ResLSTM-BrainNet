# ResLSTM-BrainNet

**Reproducible Brain MRI Classification Research with ResNet50 & Spatial-Token LSTM (PyTorch)**

> [!WARNING]
> **Research and educational demonstration only. Not clinically validated and not intended for medical diagnosis or treatment decisions.**

---

## Overview

ResLSTM-BrainNet investigates 4-class 2D brain MRI classification (`glioma`, `meningioma`, `notumor`, `pituitary`) in PyTorch with:
- **Dataset Integrity & Leakage Detection**: SHA-256, decoded-pixel hashing, and two-stage `dhash` + pixel-verified near-duplicate grouping (`7,023` files audited; `297` exact copies and `79` cross-split exact duplicate groups identified).
- **Leakage-Free Grouped Splitting**: Deterministic `70/15/15` stratified split (`4,617` train / `990` val / `990` test) isolated by `5,724` duplicate groups.
- **Architectural Comparison**: Benchmarks majority-class, scratch `LightweightCNN`, `ResNet50Classifier` (GAP), `LegacyModelBrain` (`seq_len=1` LSTM), `SpatialResLSTM` (`49` spatial tokens from `7x7` feature map), and `SpatialResBiLSTM`.
- **Calibration & Explainability**: Validation-fitted temperature scaling (ECE, NLL, Brier, selective abstention) and aligned `register_full_backward_hook` Grad-CAM.
- **Apple Silicon M1 Optimization**: Auto-detects `mps`, `cuda`, and `cpu` with `weights_only=True` checkpoint loading.

---

## Leakage-Free Results (`N=990` Isolated Test Set)

| Model | Params | Test Accuracy | Test Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|
| Majority-Class Baseline | 0 | 26.36% | 0.1043 | 0.5000 |
| `LightweightCNN` (Scratch) | 389,060 | 85.66% | 0.8548 | 0.9687 |
| **`ResNet50Classifier` (GAP)** | 23,516,228 | **97.58%** | **0.9753** | **0.9992** |
| `LegacyModelBrain` (`seq_len=1`) | 25,872,964 | 97.07% | 0.9699 | 0.9990 |
| `SpatialResLSTM` (`seq_len=49`) | 24,243,268 | 97.07% | 0.9698 | 0.9978 |
| `SpatialResBiLSTM` (`seq_len=49`) | 24,441,412 | 96.57% | 0.9645 | 0.9979 |

*Historical note*: The legacy checkpoint `models/model_brain.pth` achieved `98.70%` on `dataset/Testing`, which was inflated by `103` test files matching `dataset/Training`. On the leakage-free split, `ResNet50Classifier` outperforms the hybrid LSTM variants (`p = 0.4583`, McNemar test).

---

## Project Structure

```text
ResLSTM-BrainNet/
├── src/reslstm_brainnet/
│   ├── data/            # Dataset audit, grouped splitting, transforms, dataset loader
│   ├── models/          # LightweightCNN, ResNet50Classifier, LegacyModelBrain, SpatialResLSTM
│   ├── training/        # YAML-driven resumable training loop (MPS/CUDA/CPU)
│   ├── evaluation/      # Metrics, bootstrap CIs, calibration, runner, benchmarks
│   ├── explainability/  # Corrected Grad-CAM with full backward hooks
│   ├── inference/       # Safe weights_only=True predictor with abstention
│   └── cli.py           # CLI entrypoints
├── configs/             # Experiment YAML configurations
├── tests/               # Pytest suite (synthetic fixtures, CI-safe)
├── docs/                # Audit, dataset/model cards, methodology, ablations, interview prep
├── scripts/             # Legacy compatibility scripts (repaired)
├── app.py               # Local Streamlit research demo
├── pyproject.toml       # Package & tool configuration
└── requirements.txt     # Core & demo dependencies
```

---

## Quickstart

```bash
pip install -r requirements.txt
pip install -e ".[dev]" --no-deps

# Run static checks & synthetic test suite
ruff check src tests
pytest -v

# Launch local research demo (requires a trained checkpoint)
streamlit run app.py
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for full dataset audit, splitting, training, evaluation, and benchmarking commands.

---

## Documentation Index
- [Baseline Research Audit](docs/BASELINE_RESEARCH_AUDIT.md)
- [Dataset Card](docs/DATASET_CARD.md) | [Dataset Integrity](docs/DATASET_INTEGRITY.md)
- [Model Card](docs/MODEL_CARD.md) | [Architecture](docs/ARCHITECTURE.md)
- [Methodology](docs/METHODOLOGY.md) | [Reproducibility](docs/REPRODUCIBILITY.md)
- [Experiment Results](docs/EXPERIMENT_RESULTS.md) | [Ablation Study](docs/ABLATION_STUDY.md)
- [Generalization & Limitations](docs/GENERALIZATION_AND_LIMITATIONS.md)
- [Placement Readiness & 32 Interview Q&As](docs/PLACEMENT_READINESS.md)
- [Final Research Audit](docs/FINAL_RESEARCH_AUDIT.md)

## License
For academic and research purposes only.
