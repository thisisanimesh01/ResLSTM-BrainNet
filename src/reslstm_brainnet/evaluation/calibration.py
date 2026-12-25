"""Confidence calibration, temperature scaling, and selective abstention analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax


def compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float | int]] = []
    n = len(y_true)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
        bins_info.append(
            {
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
            }
        )

    return {"ece": float(ece), "n_bins": n_bins, "bins": bins_info}


def compute_nll_and_brier(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute multiclass Negative Log Likelihood (NLL) and Brier score."""
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0 - eps)
    n = len(y_true)
    nll = float(-np.mean(np.log(clipped[np.arange(n), y_true])))

    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {"nll": nll, "brier_score": brier}


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""

    def nll_loss(log_t: float) -> float:
        temp = float(np.exp(log_t))
        scaled = softmax(val_logits / temp, axis=1)
        return compute_nll_and_brier(val_labels, scaled)["nll"]

    res = minimize_scalar(nll_loss, bounds=(-2.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply fitted temperature scaling to logits and return calibrated probabilities."""
    if temperature <= 0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    return softmax(logits / temperature, axis=1)


def selective_prediction_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
) -> list[dict[str, float | int]]:
    """Evaluate accuracy and coverage when abstaining below confidence thresholds."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    n = len(y_true)
    results: list[dict[str, float | int]] = []
    for t in thresholds:
        keep = conf >= t
        kept = int(keep.sum())
        coverage = kept / n if n > 0 else 0.0
        acc = float((preds[keep] == y_true[keep]).mean()) if kept > 0 else 0.0
        results.append(
            {
                "threshold": float(t),
                "kept_samples": kept,
                "abstained_samples": int(n - kept),
                "coverage": float(coverage),
                "selective_accuracy": acc,
            }
        )
    return results


def evaluate_calibration(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Fit temperature on validation logits only, then evaluate uncalibrated vs calibrated test."""
    uncal_probs = softmax(test_logits, axis=1)
    temp = fit_temperature(val_logits, val_labels)
    cal_probs = apply_temperature(test_logits, temp)

    uncal_ece = compute_ece(test_labels, uncal_probs, n_bins=n_bins)
    cal_ece = compute_ece(test_labels, cal_probs, n_bins=n_bins)

    uncal_scores = compute_nll_and_brier(test_labels, uncal_probs)
    cal_scores = compute_nll_and_brier(test_labels, cal_probs)

    return {
        "fitted_temperature": temp,
        "uncalibrated": {
            "ece": uncal_ece["ece"],
            **uncal_scores,
            "mean_confidence": float(uncal_probs.max(axis=1).mean()),
            "bins": uncal_ece["bins"],
            "selective_prediction": selective_prediction_curve(test_labels, uncal_probs),
        },
        "calibrated": {
            "ece": cal_ece["ece"],
            **cal_scores,
            "mean_confidence": float(cal_probs.max(axis=1).mean()),
            "bins": cal_ece["bins"],
            "selective_prediction": selective_prediction_curve(test_labels, cal_probs),
        },
    }


def plot_reliability_diagram(
    cal_result: dict[str, Any],
    output_path: str | Path,
    title: str = "Reliability Diagram (Test Set)",
) -> None:
    """Plot uncalibrated vs temperature-scaled reliability diagram."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for key, label, marker in (
        ("uncalibrated", f"Uncalibrated (ECE={cal_result['uncalibrated']['ece']:.4f})", "o"),
        ("calibrated", f"Temp-Scaled T={cal_result['fitted_temperature']:.2f} (ECE={cal_result['calibrated']['ece']:.4f})", "s"),
    ):
        bins = cal_result[key]["bins"]
        confs = [b["avg_confidence"] for b in bins if b["count"] > 0]
        accs = [b["avg_accuracy"] for b in bins if b["count"] > 0]
        ax.plot(confs, accs, marker=marker, linewidth=2, label=label)

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
