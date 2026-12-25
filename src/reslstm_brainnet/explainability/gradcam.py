"""Corrected Grad-CAM implementation using register_full_backward_hook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class GradCAMResult:
    heatmap: np.ndarray  # (H_orig, W_orig) in [0, 1]
    raw_cam: np.ndarray  # (h_feat, w_feat) in [0, 1]
    target_class: int
    predicted_class: int
    probabilities: np.ndarray
    grad_norm: float
    activation_shape: tuple[int, ...]


def resolve_target_layer(model: nn.Module) -> nn.Module:
    """Resolve the last spatial convolutional layer/block for Grad-CAM."""
    if hasattr(model, "conv_backbone"):
        backbone = getattr(model, "conv_backbone")
        if isinstance(backbone, nn.Sequential) and len(backbone) > 0:
            return backbone[-1]
        return backbone
    if hasattr(model, "feature_extractor"):
        # LegacyModelBrain includes AdaptiveAvgPool2d at [-1]; [-2] is layer4
        feat = getattr(model, "feature_extractor")
        if isinstance(feat, nn.Sequential) and len(feat) >= 2:
            return feat[-2]
    if hasattr(model, "features"):
        feat = getattr(model, "features")
        if isinstance(feat, nn.Sequential):
            # LightweightCNN ends with AdaptiveAvgPool2d at [-1]; [-2] is ReLU after last conv
            for m in reversed(list(feat)):
                if isinstance(m, nn.Conv2d):
                    return m
    raise ValueError(f"Could not resolve convolutional target layer for {type(model).__name__}")


class GradCAM:
    """Grad-CAM attribution extractor with safe hook management."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer or resolve_target_layer(model)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: Optional[tuple[int, int]] = None,
    ) -> GradCAMResult:
        """Compute Grad-CAM for a single input tensor (1, C, H, W).

        Args:
            input_tensor: Preprocessed input tensor of shape (1, 3, H, W).
            target_class: Class index to explain; defaults to argmax prediction.
            output_size: (width, height) to resize heatmap for exact overlay alignment.
        """
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(f"Expected input_tensor shape (1, C, H, W), got {tuple(input_tensor.shape)}")

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_module: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            activations.append(out.detach())

        def bwd_hook(_module: nn.Module, _grad_in: tuple, grad_out: tuple) -> None:
            if grad_out[0] is not None:
                gradients.append(grad_out[0].detach())

        h_fwd = self.target_layer.register_forward_hook(fwd_hook)
        h_bwd = self.target_layer.register_full_backward_hook(bwd_hook)

        was_training = self.model.training
        self.model.eval()
        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            pred_cls = int(logits.argmax(dim=1).item())
            tgt_cls = pred_cls if target_class is None else int(target_class)

            score = logits[0, tgt_cls]
            score.backward()

            if not activations or not gradients:
                raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

            act = activations[0]  # (1, C, H_f, W_f)
            grad = gradients[0]  # (1, C, H_f, W_f)
            grad_norm = float(grad.norm().item())

            weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            cam = (weights * act).sum(dim=1).squeeze(0)  # (H_f, W_f)
            cam = torch.relu(cam)
            cam_np = cam.cpu().numpy().astype(np.float32)
            max_val = float(cam_np.max())
            if max_val > 1e-8:
                cam_np = cam_np / max_val
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            if output_size is None:
                w_out, h_out = int(input_tensor.shape[3]), int(input_tensor.shape[2])
            else:
                w_out, h_out = output_size

            cam_pil = Image.fromarray((cam_np * 255).astype(np.uint8)).resize(
                (w_out, h_out), Image.Resampling.BILINEAR
            )
            heatmap = np.asarray(cam_pil, dtype=np.float32) / 255.0

            return GradCAMResult(
                heatmap=heatmap,
                raw_cam=cam_np,
                target_class=tgt_cls,
                predicted_class=pred_cls,
                probabilities=probs,
                grad_norm=grad_norm,
                activation_shape=tuple(act.shape),
            )
        finally:
            h_fwd.remove()
            h_bwd.remove()
            self.model.train(was_training)


def save_gradcam_overlay(
    image: Image.Image,
    heatmap: np.ndarray,
    output_path: str | Path,
    title: str = "Grad-CAM Attribution",
) -> None:
    """Save side-by-side original image and aligned Grad-CAM overlay."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(image)
    axes[0].set_title("Input MRI")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[1].set_title(title)
    axes[1].axis("off")

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
