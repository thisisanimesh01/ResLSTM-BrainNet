"""Comprehensive multiclass classification metrics, ROC/PR curves, and bootstrap CIs."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def validate_probabilities(probs: np.ndarray, num_classes: int) -> np.ndarray:
    """Validate and normalize probability matrix of shape (N, C)."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != num_classes:
        raise ValueError(f"Expected probabilities shape (N, {num_classes}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities contain NaN or Inf values.")
    if np.any(arr < -1e-6) or np.any(arr > 1.0 + 1e-6):
        raise ValueError("Probabilities must be in [0, 1].")
    arr = np.clip(arr, 0.0, 1.0)
    row_sums = arr.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("Probability rows must have positive sum.")
    return arr / row_sums


def compute_ovr_sensitivity_specificity(cm: np.ndarray) -> dict[str, list[float]]:
    """Compute one-vs-rest sensitivity (recall) and specificity per class from confusion matrix."""
    total = cm.sum()
    sensitivities: list[float] = []
    specificities: list[float] = []
    for idx in range(cm.shape[0]):
        tp = float(cm[idx, idx])
        fn = float(cm[idx, :].sum() - tp)
        fp = float(cm[:, idx].sum() - tp)
        tn = float(total - tp - fn - fp)
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivities.append(sens)
        specificities.append(spec)
    return {"sensitivity": sensitivities, "specificity": specificities}


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Any,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Non-parametric percentile bootstrap confidence interval (assumes i.i.d. test samples)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return {"mean": 0.0, "lower": 0.0, "upper": 0.0}
    scores = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores[b] = metric_fn(y_true[idx], y_pred[idx])
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(scores.mean()),
        "lower": float(np.quantile(scores, alpha)),
        "upper": float(np.quantile(scores, 1.0 - alpha)),
    }


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete multiclass evaluation metrics from ground-truth IDs and probabilities."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    num_classes = len(class_names)
    probs_arr = validate_probabilities(probs, num_classes=num_classes)
    if len(y_true_arr) != len(probs_arr):
        raise ValueError("y_true and probs length mismatch.")

    y_pred_arr = probs_arr.argmax(axis=1)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    ovr = compute_ovr_sensitivity_specificity(cm)
    cls_rep = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    per_class: dict[str, dict[str, float | int]] = {}
    present_classes = set(np.unique(y_true_arr).tolist())
    roc_aucs: dict[str, float | None] = {}
    pr_aucs: dict[str, float | None] = {}

    for i, cname in enumerate(class_names):
        y_bin = (y_true_arr == i).astype(np.int64)
        if i in present_classes and len(np.unique(y_bin)) == 2:
            roc_val: float | None = float(roc_auc_score(y_bin, probs_arr[:, i]))
            pr_val: float | None = float(average_precision_score(y_bin, probs_arr[:, i]))
        else:
            roc_val = None
            pr_val = None
        roc_aucs[cname] = roc_val
        pr_aucs[cname] = pr_val
        per_class[cname] = {
            "precision": float(cls_rep[cname]["precision"]),
            "recall": float(cls_rep[cname]["recall"]),
            "f1": float(cls_rep[cname]["f1-score"]),
            "support": int(cls_rep[cname]["support"]),
            "sensitivity": float(ovr["sensitivity"][i]),
            "specificity": float(ovr["specificity"][i]),
            "ovr_roc_auc": roc_val,
            "ovr_ap": pr_val,
        }

    valid_rocs = [v for v in roc_aucs.values() if v is not None]
    valid_prs = [v for v in pr_aucs.values() if v is not None]
    macro_roc_auc = float(np.mean(valid_rocs)) if valid_rocs else None
    macro_pr_auc = float(np.mean(valid_prs)) if valid_prs else None

    acc_ci = bootstrap_metric_ci(
        y_true_arr, y_pred_arr, accuracy_score, n_bootstrap=n_bootstrap, seed=seed
    )
    f1_ci = bootstrap_metric_ci(
        y_true_arr,
        y_pred_arr,
        lambda yt, yp: precision_recall_fscore_support(
            yt, yp, labels=labels, average="macro", zero_division=0
        )[2],
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    return {
        "n_samples": int(len(y_true_arr)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "macro_roc_auc": macro_roc_auc,
        "macro_pr_auc": macro_pr_auc,
        "accuracy_ci95": acc_ci,
        "macro_f1_ci95": f1_ci,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
        "ci_assumption": "Non-parametric i.i.d. sample bootstrap; patient-level clustering is unknown.",
    }
