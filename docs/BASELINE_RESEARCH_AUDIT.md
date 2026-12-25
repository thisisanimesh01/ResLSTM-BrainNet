# Baseline Research Audit (RBN-01)

**Audited Baseline Commit**: `b4ad2261c2723abfd37be729438c250767758862` (`origin/main`)  
**Legacy Checkpoint**: `models/model_brain.pth` (103,815,851 bytes; SHA-256 `d3795b1872fce2d561522b047f481a486c6e333ce267ec96c519c74c2bae121d`)

---

## 1. Audited Files & Baseline Inventory
- `scripts/model_brain.py`: `ModelBrain(nn.Module)`
- `scripts/train.py`: training loop (10 epochs, Adam `lr=1e-4`, batch size 16, 80/20 `random_split`)
- `scripts/evaluate.py`: standalone evaluation script
- `scripts/predict.py`: single-image prediction helper
- `scripts/generate_results.py`: figure generation and Grad-CAM
- `scripts/utils.py`: matplotlib/seaborn plotting helpers
- `scripts/visualize_model.py`: `torchview` architecture diagram generator
- `readme.md`, `requirement.txt`, `notebooks/training_notebook.ipynb` (0 bytes, empty)

## 2. Model Architecture & Parameter Count
`ModelBrain` consists of:
1. **Backbone**: `resnet50(weights=ResNet50_Weights.DEFAULT)` with final `fc` removed (`list(resnet.children())[:-1]`), which **retains `AdaptiveAvgPool2d((1, 1))`** and outputs `(B, 2048, 1, 1)`.
2. **Projection**: `nn.Linear(2048, 512)` (no activation, no normalization, no dropout).
3. **Sequence Module**: `nn.LSTM(input_size=512, hidden_size=256, num_layers=2, batch_first=True)` fed with `features.unsqueeze(1)` of shape `(B, 1, 512)`.
4. **Classifier**: `nn.Linear(256, 4)`.

- **Total Parameters**: `25,872,964` (`25.87M`)
- **Trainable Parameters**: `25,872,964` (`100%`)
- **Critical Architectural Limitation**: Because `AdaptiveAvgPool2d((1, 1))` collapses spatial dimensions before the LSTM, the LSTM receives a sequence of length `1`. A 2-layer LSTM over a single timestep performs gated nonlinear projections on one vector rather than sequential spatial modeling.

## 3. Historical Checkpoint Evaluation (Affected by Dataset Leakage)
Re-evaluating the preserved legacy checkpoint `models/model_brain.pth` on `dataset/Testing` (1,311 images) using the legacy preprocessing (`Resize(224, 224)`, `Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])`) on Apple M1 MPS (`26.02s`):

- **Historical Test Accuracy**: **98.70%** (1,294 / 1,311) *(vs ~98.86% previously reported)*
- **Macro F1**: **0.9860** | **Weighted F1**: **0.9870**
- **Per-Class Metrics**:
  - `glioma` (300): Precision `0.9931`, Recall `0.9567`, F1 `0.9745`
  - `meningioma` (306): Precision `0.9558`, Recall `0.9902`, F1 `0.9727`
  - `notumor` (405): Precision `1.0000`, Recall `1.0000`, F1 `1.0000`
  - `pituitary` (300): Precision `0.9967`, Recall `0.9967`, F1 `0.9967`

> [!WARNING]
> **Leakage Caveat**: `dataset/Testing` contains 103 files that are byte-for-byte identical to files in `dataset/Training` (across 79 cross-split duplicate groups), plus additional near-duplicates. Therefore, 98.70% / 98.86% is **not** a leakage-free generalization estimate.

## 4. Confirmed Implementation & Reproducibility Defects
1. **Broken Evaluation Script (`scripts/evaluate.py`)**: Calls `plot_confusion_matrix(y_true, y_pred, classes)` and `plot_performance(y_true, y_pred, classes)` with 3 arguments, whereas `scripts/utils.py` defines both functions with 2 arguments (`(cm, classes)` and `(report, classes)`), causing `TypeError` on execution.
2. **Data Leakage & Unseeded Split (`scripts/train.py`)**: Uses unseeded `torch.utils.data.random_split` on `dataset/Training` without duplicate grouping, and evaluates on `dataset/Testing` which shares 103 exact duplicates with `dataset/Training`.
3. **Preprocessing Mismatch**: Uses `Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])` with ImageNet-pretrained `ResNet50_Weights.DEFAULT` instead of ImageNet statistics (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`). `scripts/predict.py` passes 1-element `[0.5]` lists.
4. **Deprecated & Misaligned Grad-CAM (`scripts/generate_results.py`)**: Uses deprecated `register_backward_hook` and overlays a `224x224` resized CAM onto the unresized original `PIL.Image`, causing spatial misalignment whenever source dimensions differ from `224x224`.
5. **Unnecessary Weight Download at Inference**: `ModelBrain.__init__` unconditionally calls `resnet50(weights=ResNet50_Weights.DEFAULT)` even when loading a saved checkpoint.
6. **Unsafe Checkpoint Loading**: `torch.load(...)` is called without `weights_only=True`.
7. **No Apple MPS Support**: Device selection checks only `cuda` vs `cpu`.
8. **Repository & Documentation Hygiene**:
   - `readme.md` lists `TensorFlow/Keras` (actual code is PyTorch), `requirements.txt` (actual file is `requirement.txt`), and root `train.py` / `data/` (actual paths `scripts/train.py` / `dataset/`).
   - `notebooks/training_notebook.ipynb` is empty (0 bytes).
   - `.gitignore` ignores `data/` and `datasets/` but not `dataset/`, and `__pycache__/*.pyc` files are tracked in Git.
