"""Tests for classification metrics, calibration, and Grad-CAM."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from reslstm_brainnet import CLASS_NAMES
from reslstm_brainnet.evaluation.calibration import evaluate_calibration
from reslstm_brainnet.evaluation.metrics import compute_classification_metrics
from reslstm_brainnet.explainability.gradcam import GradCAM
from reslstm_brainnet.models.architectures import SpatialResLSTM


def test_classification_metrics_and_invalid_inputs() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    probs = np.array(
        [
            [0.85, 0.05, 0.05, 0.05],
            [0.70, 0.10, 0.10, 0.10],
            [0.10, 0.75, 0.10, 0.05],
            [0.60, 0.25, 0.10, 0.05],  # misclassified
            [0.05, 0.05, 0.80, 0.10],
            [0.05, 0.05, 0.85, 0.05],
            [0.05, 0.05, 0.05, 0.85],
            [0.10, 0.10, 0.10, 0.70],
        ]
    )
    m = compute_classification_metrics(y_true, probs, CLASS_NAMES, n_bootstrap=50, seed=42)
    assert m["n_samples"] == 8
    assert sum(sum(row) for row in m["confusion_matrix"]) == 8
    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert m["macro_roc_auc"] is not None

    with pytest.raises(ValueError):
        compute_classification_metrics(y_true, np.array([[np.nan, 0.5, 0.5, 0.0]] * 8), CLASS_NAMES)


def test_calibration_pipeline() -> None:
    rng = np.random.default_rng(42)
    val_logits = rng.normal(size=(40, 4))
    val_labels = rng.integers(0, 4, size=40)
    test_logits = rng.normal(size=(40, 4))
    test_labels = rng.integers(0, 4, size=40)

    cal = evaluate_calibration(val_logits, val_labels, test_logits, test_labels)
    assert cal["fitted_temperature"] > 0.0
    assert 0.0 <= cal["uncalibrated"]["ece"] <= 1.0
    assert 0.0 <= cal["calibrated"]["ece"] <= 1.0
    assert len(cal["calibrated"]["selective_prediction"]) > 0


def test_gradcam_hook_cleanup_and_output_range() -> None:
    model = SpatialResLSTM(num_classes=4, pretrained=False)
    cam = GradCAM(model)
    x = torch.randn(1, 3, 224, 224)
    res = cam.generate(x, output_size=(128, 96))

    assert res.heatmap.shape == (96, 128)
    assert float(res.heatmap.min()) >= 0.0
    assert float(res.heatmap.max()) <= 1.0
    assert len(cam.target_layer._forward_hooks) == 0
    assert len(cam.target_layer._backward_hooks) == 0
