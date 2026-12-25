# Engineering Decisions

## ADR-001: Preserve Historical Baseline & Separate Legacy Entry Points
- **Context**: `scripts/model_brain.py` and `models/model_brain.pth` represent the historical baseline (~98.86% reported on leaked `dataset/Testing`).
- **Decision**: Keep `ModelBrain` available as `LegacyModelBrain` / legacy architecture in the refactored `src/reslstm_brainnet/models/` package and preserve `scripts/` compatibility wrappers, while introducing `SpatialResLSTM` for the improved spatial-token architecture.
- **Rationale**: Enables direct, reproducible comparison between the historical single-step LSTM and the improved spatial-token LSTM.

## ADR-002: Dataset Redistribution & Git Tracking Policy
- **Context**: The repository currently tracks 7,025 files under `dataset/` and `models/model_brain.pth` (103.8 MB) in commit `b4ad2261c2723abfd37be729438c250767758862`.
- **Decision**: Do not rewrite Git history (`git filter-repo` / force-push prohibited). Add `dataset/`, `*.pth`, `*.pt`, `artifacts/` to `.gitignore` for new changes, preserve local `dataset/` and `models/model_brain.pth` on disk, and document owner actions for existing repository history.
- **Rationale**: Prevents accidental upload of new raw medical images or 100 MB+ model binaries while keeping Git history intact.

## ADR-003: Hardware-Aware Training on Apple Silicon M1 (8 GB)
- **Context**: Local machine is Apple M1 with 8 GB unified memory (`torch 2.8.0` with MPS support).
- **Decision**: Implement automatic device selection (`mps` -> `cuda` -> `cpu`), `num_workers=0` default on macOS/MPS to avoid multiprocessing memory duplication, batch size 16 with optional gradient accumulation, and `weights_only=True` checkpoint loading.
- **Rationale**: Prevents out-of-memory crashes on 8 GB M1 while maintaining full reproducibility and CUDA/CPU portability.

## ADR-004: ImageNet Normalization for Pretrained ResNet50
- **Context**: Legacy scripts used `Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])` with `ResNet50_Weights.DEFAULT`.
- **Decision**: Use standard ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) for all new experiments, while preserving `[0.5, 0.5, 0.5]` exclusively for evaluating the legacy checkpoint `models/model_brain.pth`.
- **Rationale**: Matches `ResNet50_Weights.DEFAULT` pretraining statistics without invalidating historical checkpoint evaluation.
