"""Full test-set evaluation, calibration, confusion matrix plotting, and error analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader

from reslstm_brainnet import CLASS_NAMES
from reslstm_brainnet.data.dataset import ManifestImageDataset
from reslstm_brainnet.data.transforms import build_eval_transform
from reslstm_brainnet.evaluation.calibration import evaluate_calibration, plot_reliability_diagram
from reslstm_brainnet.evaluation.metrics import compute_classification_metrics
from reslstm_brainnet.models.architectures import ModelConfig, build_model
from reslstm_brainnet.training.trainer import predict_loader
from reslstm_brainnet.utils.reproducibility import get_device


def plot_confusion_matrix_pair(
    cm: np.ndarray,
    cm_norm: np.ndarray,
    class_names: tuple[str, ...],
    output_path: Path,
    title: str,
) -> None:
    """Plot raw and row-normalized confusion matrices side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axes[0]
    )
    axes[0].set_title(f"{title} (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} (Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def evaluate_experiment(
    experiment_dir: str | Path,
    dataset_root: str | Path = "dataset",
    splits_dir: str | Path = "artifacts/splits",
    device_pref: str = "auto",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate a trained experiment on the isolated test split and fit val calibration."""
    exp_dir = Path(experiment_dir)
    meta = json.loads((exp_dir / "experiment_metadata.json").read_text(encoding="utf-8"))
    cfg_dict = meta["config"]
    model_dict = dict(cfg_dict["model"])
    model_dict["pretrained"] = False
    model_cfg = ModelConfig(**model_dict)

    device = get_device(device_pref)
    model = build_model(model_cfg).to(device)
    state = torch.load(exp_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    eval_tf = build_eval_transform(
        image_size=int(cfg_dict.get("image_size", 224)),
        normalization=cfg_dict.get("normalization", "imagenet"),
    )

    val_df = pd.read_csv(Path(splits_dir) / "val.csv")
    test_df = pd.read_csv(Path(splits_dir) / "test.csv")

    val_loader = DataLoader(
        ManifestImageDataset(val_df, dataset_root, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        ManifestImageDataset(test_df, dataset_root, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
    )

    val_y, val_logits, val_probs = predict_loader(model, val_loader, device)
    test_y, test_logits, test_probs = predict_loader(model, test_loader, device)

    test_metrics = compute_classification_metrics(
        test_y, test_probs, CLASS_NAMES, n_bootstrap=1000, seed=int(cfg_dict.get("seed", 42))
    )
    val_metrics = compute_classification_metrics(
        val_y, val_probs, CLASS_NAMES, n_bootstrap=500, seed=int(cfg_dict.get("seed", 42))
    )
    cal_report = evaluate_calibration(val_logits, val_y, test_logits, test_y)

    # Save per-sample test predictions locally
    pred_ids = test_probs.argmax(axis=1)
    pred_df = test_df[["rel_path", "label", "group_id"]].copy()
    pred_df["true_idx"] = test_y
    pred_df["pred_idx"] = pred_ids
    pred_df["pred_label"] = [CLASS_NAMES[i] for i in pred_ids]
    pred_df["correct"] = pred_df["true_idx"] == pred_df["pred_idx"]
    pred_df["confidence"] = test_probs.max(axis=1)
    for i, cname in enumerate(CLASS_NAMES):
        pred_df[f"prob_{cname}"] = test_probs[:, i]
    pred_df.to_csv(exp_dir / "test_predictions.csv", index=False)

    # Error analysis summary
    errors_df = pred_df[~pred_df["correct"]]
    top_confusions = (
        errors_df.groupby(["label", "pred_label"]).size().sort_values(ascending=False).head(10)
    )
    high_conf_errors = errors_df.sort_values("confidence", ascending=False).head(10)
    low_conf_correct = (
        pred_df[pred_df["correct"]].sort_values("confidence", ascending=True).head(10)
    )

    error_summary = {
        "total_errors": int(len(errors_df)),
        "top_confusion_pairs": [
            {"true": k[0], "pred": k[1], "count": int(v)} for k, v in top_confusions.items()
        ],
        "high_confidence_errors": high_conf_errors[
            ["rel_path", "label", "pred_label", "confidence"]
        ].to_dict(orient="records"),
        "low_confidence_correct": low_conf_correct[
            ["rel_path", "label", "pred_label", "confidence"]
        ].to_dict(orient="records"),
    }

    # Plots
    plot_confusion_matrix_pair(
        np.array(test_metrics["confusion_matrix"]),
        np.array(test_metrics["confusion_matrix_normalized"]),
        CLASS_NAMES,
        exp_dir / "test_confusion_matrix.png",
        title=cfg_dict.get("experiment_name", "Model"),
    )
    plot_reliability_diagram(
        cal_report,
        exp_dir / "reliability_diagram.png",
        title=f"Reliability Diagram — {cfg_dict.get('experiment_name', 'Model')}",
    )

    full_eval = {
        "experiment_name": cfg_dict.get("experiment_name"),
        "device_used": str(device),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "calibration": cal_report,
        "error_analysis": error_summary,
    }
    (exp_dir / "test_evaluation.json").write_text(json.dumps(full_eval, indent=2), encoding="utf-8")
    return full_eval
