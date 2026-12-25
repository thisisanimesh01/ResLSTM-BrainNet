"""Safe inference interface with optional calibration, abstention, and Grad-CAM."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from reslstm_brainnet import CLASS_NAMES
from reslstm_brainnet.data.dataset import load_rgb_image
from reslstm_brainnet.data.transforms import build_eval_transform
from reslstm_brainnet.explainability.gradcam import GradCAM
from reslstm_brainnet.models.architectures import ModelConfig, build_model
from reslstm_brainnet.utils.reproducibility import get_device


@dataclass
class PredictionOutput:
    image_path: str
    predicted_class: str
    abstained: bool
    confidence: float
    probabilities: dict[str, float]
    temperature: float
    abstention_threshold: float
    gradcam_heatmap: Optional[np.ndarray] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "predicted_class": self.predicted_class,
            "abstained": self.abstained,
            "confidence": round(self.confidence, 6),
            "probabilities": {k: round(v, 6) for k, v in self.probabilities.items()},
            "temperature": self.temperature,
            "abstention_threshold": self.abstention_threshold,
        }


class BrainMRIPredictor:
    """Inference wrapper loading weights safely with weights_only=True."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_config: Optional[ModelConfig] = None,
        metadata_path: Optional[str | Path] = None,
        normalization: str = "imagenet",
        image_size: int = 224,
        temperature: float = 1.0,
        abstention_threshold: float = 0.0,
        device: str = "auto",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = get_device(device)
        self.temperature = float(temperature)
        self.abstention_threshold = float(abstention_threshold)

        # Load config from metadata JSON if available
        if model_config is None:
            meta_file = (
                Path(metadata_path)
                if metadata_path
                else self.checkpoint_path.parent / "experiment_metadata.json"
            )
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                cfg_dict = meta.get("config", {})
                model_dict = dict(cfg_dict.get("model", {}))
                model_dict["pretrained"] = False
                model_config = ModelConfig(**model_dict)
                normalization = cfg_dict.get("normalization", normalization)
                image_size = int(cfg_dict.get("image_size", image_size))
            else:
                model_config = ModelConfig(model_type="legacy_reslstm", pretrained=False)
                normalization = "legacy"

        # Never download pretrained weights during inference
        no_dl_cfg = ModelConfig(**{**model_config.to_dict(), "pretrained": False})
        self.model_config = no_dl_cfg
        self.normalization = normalization
        self.image_size = image_size
        self.transform = build_eval_transform(image_size=image_size, normalization=normalization)

        self.model: nn.Module = build_model(no_dl_cfg).to(self.device)
        state_dict = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict_image(
        self,
        image_path: str | Path,
        with_gradcam: bool = False,
    ) -> PredictionOutput:
        """Predict class probabilities for a single MRI image."""
        img = load_rgb_image(image_path)
        orig_size = img.size  # (W, H)
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            scaled = logits / max(self.temperature, 1e-6)
            probs = torch.softmax(scaled, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx])
        abstained = conf < self.abstention_threshold
        pred_label = "ABSTAIN" if abstained else CLASS_NAMES[pred_idx]

        heatmap = None
        if with_gradcam:
            cam_gen = GradCAM(self.model)
            cam_res = cam_gen.generate(tensor, target_class=pred_idx, output_size=orig_size)
            heatmap = cam_res.heatmap

        return PredictionOutput(
            image_path=str(image_path),
            predicted_class=pred_label,
            abstained=abstained,
            confidence=conf,
            probabilities={cname: float(probs[i]) for i, cname in enumerate(CLASS_NAMES)},
            temperature=self.temperature,
            abstention_threshold=self.abstention_threshold,
            gradcam_heatmap=heatmap,
        )

    def predict_batch(
        self,
        image_paths: list[str | Path],
        with_gradcam: bool = False,
    ) -> list[PredictionOutput]:
        """Predict class probabilities for a list of image paths."""
        return [self.predict_image(p, with_gradcam=with_gradcam) for p in image_paths]
