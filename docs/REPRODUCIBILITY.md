# Reproducibility Guide (RBN-19)

## 1. Environment & Dependencies
- **Verified Python**: `3.13.6` (macOS arm64) and `3.11` (Ubuntu CI)
- **Verified PyTorch**: `2.8.0` (`torchvision 0.23.0`) with Apple MPS & CPU
- **Install**:
  ```bash
  pip install -r requirements.txt
  pip install -e ".[dev]" --no-deps
  ```

## 2. End-to-End Reproduction Commands
All commands should be run from the repository root with `PYTHONPATH=src` (or after `pip install -e .`).

### Step 1: Dataset Integrity Audit
```bash
PYTHONPATH=src python3 -m reslstm_brainnet.cli audit_main \
  --dataset-root dataset --output-dir artifacts/audit --near-dup-hamming 4
```

### Step 2: Leakage-Free Grouped Split Generation
```bash
PYTHONPATH=src python3 -m reslstm_brainnet.cli split_main \
  --manifest artifacts/audit/dataset_manifest.csv --output-dir artifacts/splits --seed 42
```

### Step 3: Train & Evaluate Experiments
```bash
PYTHONPATH=src python3 -c "
import yaml
from reslstm_brainnet.training.trainer import TrainConfig, train_experiment
from reslstm_brainnet.evaluation.runner import evaluate_experiment
cfg = TrainConfig.from_dict(yaml.safe_load(open('configs/exp05_spatial_reslstm.yaml')))
train_experiment(cfg)
evaluate_experiment(cfg.output_dir)
"
```

### Step 4: Inference & Grad-CAM
```bash
PYTHONPATH=src python3 -c "
import json
from reslstm_brainnet.inference.predictor import BrainMRIPredictor
p = BrainMRIPredictor('artifacts/experiments/exp05_spatial_reslstm/best_model.pt')
print(json.dumps(p.predict_image('dataset/Testing/glioma/Te-glTr_0000.jpg').to_dict(), indent=2))
"
```

### Step 5: Automated Tests & Benchmarks
```bash
PYTHONPATH=src pytest -v
ruff check src tests
PYTHONPATH=src python3 -c "from reslstm_brainnet.evaluation.benchmark import run_benchmark_suite; run_benchmark_suite('artifacts/benchmarks/benchmark_results.json')"
```

## 3. Provenance Artifacts
Each training run exports `experiment_metadata.json` containing:
- `git_sha`, `package_version`, `split_summary_sha256`
- `seed`, `device_used`, `training_duration_seconds`
- `best_epoch`, `best_val_macro_f1`, `best_checkpoint_sha256`, `parameters`
- Full `config` and per-epoch `history`
