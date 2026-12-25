"""Tests for model architectures, spatial token shapes, gradients, and synthetic training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from reslstm_brainnet import CLASS_NAMES
from reslstm_brainnet.data.audit import run_dataset_audit
from reslstm_brainnet.data.splitting import create_grouped_splits
from reslstm_brainnet.inference.predictor import BrainMRIPredictor
from reslstm_brainnet.models.architectures import ModelConfig, SpatialResLSTM, build_model
from reslstm_brainnet.training.trainer import TrainConfig, train_experiment


@pytest.mark.parametrize(
    "model_type,bidir",
    [
        ("lightweight_cnn", False),
        ("resnet50_cnn", False),
        ("legacy_reslstm", False),
        ("spatial_reslstm", False),
        ("spatial_resbilstm", True),
    ],
)
def test_model_forward_and_finite_gradients(model_type: str, bidir: bool) -> None:
    cfg = ModelConfig(model_type=model_type, num_classes=4, pretrained=False, bidirectional=bidir)
    model = build_model(cfg)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 4)

    loss = out.sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_spatial_reslstm_token_dimensions() -> None:
    model = SpatialResLSTM(num_classes=4, pretrained=False, embed_dim=128)
    x = torch.randn(2, 3, 224, 224)
    tokens = model.forward_tokens(x)
    assert tokens.shape == (2, 49, 128)


def test_synthetic_training_and_inference_roundtrip(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    rng = np.random.default_rng(7)
    for split, n_per_cls in (("Training", 4), ("Testing", 2)):
        for cname in CLASS_NAMES:
            cdir = ds_root / split / cname
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_cls):
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(cdir / f"{cname}_{i}.jpg")

    audit_dir = tmp_path / "audit"
    split_dir = tmp_path / "splits"
    run_dataset_audit(ds_root, audit_dir, near_dup_hamming=-1)
    create_grouped_splits(audit_dir / "dataset_manifest.csv", split_dir, seed=42)

    exp_dir = tmp_path / "exp"
    cfg = TrainConfig(
        experiment_name="smoke_test",
        dataset_root=str(ds_root),
        splits_dir=str(split_dir),
        output_dir=str(exp_dir),
        model=ModelConfig(model_type="lightweight_cnn", pretrained=False),
        batch_size=4,
        epochs=1,
        frozen_epochs=0,
        device="cpu",
        seed=42,
    )
    meta = train_experiment(cfg)
    assert meta["best_epoch"] == 1
    assert (exp_dir / "best_model.pt").exists()
    assert (exp_dir / "experiment_metadata.json").exists()

    predictor = BrainMRIPredictor(checkpoint_path=exp_dir / "best_model.pt", device="cpu")
    sample_img = next((ds_root / "Testing" / "glioma").glob("*.jpg"))
    pred = predictor.predict_image(sample_img, with_gradcam=True)
    assert pred.predicted_class in CLASS_NAMES
    assert np.isclose(sum(pred.probabilities.values()), 1.0, atol=1e-4)
    assert pred.gradcam_heatmap is not None
    assert pred.gradcam_heatmap.shape == (64, 64)
