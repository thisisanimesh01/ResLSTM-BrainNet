"""Hardware-aware, resumable training and validation-selection pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from reslstm_brainnet import CLASS_NAMES, __version__
from reslstm_brainnet.data.dataset import ManifestImageDataset
from reslstm_brainnet.data.transforms import build_eval_transform, build_train_transform
from reslstm_brainnet.evaluation.metrics import compute_classification_metrics
from reslstm_brainnet.models.architectures import (
    ModelConfig,
    build_model,
    count_parameters,
    set_backbone_trainable,
)
from reslstm_brainnet.utils.reproducibility import (
    get_device,
    get_git_sha,
    seed_everything,
    sha256_file,
)


@dataclass
class TrainConfig:
    experiment_name: str = "exp_spatial_reslstm"
    dataset_root: str = "dataset"
    splits_dir: str = "artifacts/splits"
    output_dir: str = "artifacts/experiments/exp_spatial_reslstm"
    model: ModelConfig = field(default_factory=ModelConfig)
    image_size: int = 224
    normalization: str = "imagenet"
    augmentation: str = "mri_safe"
    batch_size: int = 16
    grad_accum_steps: int = 1
    num_workers: int = 0
    epochs: int = 8
    frozen_epochs: int = 3
    lr: float = 3e-4
    backbone_lr: float = 5e-5
    weight_decay: float = 1e-4
    use_class_weights: bool = True
    early_stopping_patience: int = 4
    seed: int = 42
    device: str = "auto"
    resume: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model"] = self.model.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        raw = dict(data)
        model_raw = raw.pop("model", {})
        model_cfg = ModelConfig(**model_raw) if isinstance(model_raw, dict) else model_raw
        return cls(model=model_cfg, **raw)


def _compute_class_weights(train_df: pd.DataFrame, num_classes: int = 4) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    vc = train_df["label"].value_counts().to_dict()
    for idx, cname in enumerate(CLASS_NAMES):
        counts[idx] = max(vc.get(cname, 1), 1)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def _plot_learning_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["train_acc"] for h in history], marker="o", label="Train Acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], marker="s", label="Val Acc")
    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], marker="^", label="Val Macro F1")
    axes[1].set_title("Accuracy & Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, logits, probs)."""
    model.eval()
    all_labels: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(labels.numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    probs_np = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    return labels_np, logits_np, probs_np


def _build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    backbone_params: list[torch.nn.Parameter] = []
    head_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("conv_backbone.") or name.startswith("feature_extractor."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = []
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.lr})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": cfg.backbone_lr})
    return torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)


def train_experiment(cfg: TrainConfig) -> dict[str, Any]:
    """Run full training with validation-only selection, checkpointing, and artifact export."""
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = Path(cfg.splits_dir)

    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    split_summary_path = splits_dir / "split_summary.json"
    split_summary_sha = sha256_file(split_summary_path) if split_summary_path.exists() else "unknown"

    train_tf = build_train_transform(
        image_size=cfg.image_size,
        normalization=cfg.normalization,
        augmentation=cfg.augmentation,
    )
    eval_tf = build_eval_transform(
        image_size=cfg.image_size,
        normalization=cfg.normalization,
    )

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    train_ds = ManifestImageDataset(train_df, cfg.dataset_root, transform=train_tf)
    val_ds = ManifestImageDataset(val_df, cfg.dataset_root, transform=eval_tf)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )

    model = build_model(cfg.model).to(device)
    if cfg.frozen_epochs > 0:
        set_backbone_trainable(model, False)

    if cfg.use_class_weights:
        cw = _compute_class_weights(train_df, num_classes=cfg.model.num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = _build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))

    best_ckpt_path = out_dir / "best_model.pt"
    last_ckpt_path = out_dir / "last_checkpoint.pt"

    start_epoch = 1
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    if cfg.resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        if start_epoch > cfg.frozen_epochs:
            set_backbone_trainable(model, True)
            optimizer = _build_optimizer(model, cfg)
        if "optimizer_state_dict" in ckpt and start_epoch <= cfg.epochs:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass

    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        if cfg.frozen_epochs > 0 and epoch == cfg.frozen_epochs + 1:
            set_backbone_trainable(model, True)
            optimizer = _build_optimizer(model, cfg)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(cfg.epochs - cfg.frozen_epochs, 1)
            )

        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            loss_scaled = loss / max(cfg.grad_accum_steps, 1)
            loss_scaled.backward()

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        # Validation
        val_y, val_logits, val_probs = predict_loader(model, val_loader, device)
        val_loss = float(
            nn.functional.cross_entropy(
                torch.from_numpy(val_logits), torch.from_numpy(val_y)
            ).item()
        )
        val_metrics = compute_classification_metrics(
            val_y, val_probs, CLASS_NAMES, n_bootstrap=200, seed=cfg.seed
        )
        val_acc = float(val_metrics["accuracy"])
        val_f1 = float(val_metrics["macro_f1"])
        ep_dur = time.time() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_macro_f1": round(val_f1, 6),
            "backbone_trainable": epoch > cfg.frozen_epochs,
            "epoch_seconds": round(ep_dur, 2),
        }
        history.append(row)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            # Save weights-only compatible state_dict separately + metadata JSON
            torch.save(model.state_dict(), best_ckpt_path)
            np.savez_compressed(
                out_dir / "best_val_outputs.npz",
                val_logits=val_logits,
                val_labels=val_y,
            )
        else:
            epochs_no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_f1": best_val_f1,
                "best_epoch": best_epoch,
                "history": history,
            },
            last_ckpt_path,
        )

        if epochs_no_improve >= cfg.early_stopping_patience:
            break

    total_duration = time.time() - t_start
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    if history:
        _plot_learning_curves(history, out_dir / "learning_curves.png")

    param_counts = count_parameters(build_model(ModelConfig(**{**cfg.model.to_dict(), "pretrained": False})))
    ckpt_sha = sha256_file(best_ckpt_path) if best_ckpt_path.exists() else None
    ckpt_size_mb = (
        round(best_ckpt_path.stat().st_size / (1024 * 1024), 2) if best_ckpt_path.exists() else 0.0
    )

    metadata = {
        "package_version": __version__,
        "git_sha": get_git_sha(),
        "split_summary_sha256": split_summary_sha,
        "device_used": str(device),
        "training_duration_seconds": round(total_duration, 2),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": round(best_val_f1, 6),
        "best_checkpoint_path": str(best_ckpt_path),
        "best_checkpoint_sha256": ckpt_sha,
        "best_checkpoint_size_mb": ckpt_size_mb,
        "parameters": param_counts,
        "config": cfg.to_dict(),
        "history": history,
    }
    (out_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
