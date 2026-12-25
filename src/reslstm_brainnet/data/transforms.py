"""Shared preprocessing and augmentation transforms for ResLSTM-BrainNet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from torchvision import transforms

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
LEGACY_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
LEGACY_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class TransformConfig:
    image_size: int = 224
    normalization: str = "imagenet"  # "imagenet" or "legacy"
    augmentation: str = "none"  # "none" or "mri_safe"

    def mean_std(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        if self.normalization == "imagenet":
            return IMAGENET_MEAN, IMAGENET_STD
        if self.normalization == "legacy":
            return LEGACY_MEAN, LEGACY_STD
        raise ValueError(f"Unsupported normalization: {self.normalization!r}")


def build_eval_transform(
    image_size: int = 224,
    normalization: str = "imagenet",
) -> transforms.Compose:
    """Deterministic evaluation/inference transform (no random augmentations)."""
    cfg = TransformConfig(image_size=image_size, normalization=normalization, augmentation="none")
    mean, std = cfg.mean_std()
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def build_train_transform(
    image_size: int = 224,
    normalization: str = "imagenet",
    augmentation: str = "mri_safe",
) -> transforms.Compose:
    """Training transform with optional conservative MRI-safe augmentations."""
    cfg = TransformConfig(
        image_size=image_size, normalization=normalization, augmentation=augmentation
    )
    mean, std = cfg.mean_std()

    ops: list[object] = [transforms.Resize((image_size, image_size))]
    if augmentation == "mri_safe":
        # Conservative anatomical-preserving augmentations:
        # small rotation, horizontal flip, mild brightness/contrast jitter.
        # Vertical flip is avoided to preserve superior-inferior orientation.
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        )
    elif augmentation != "none":
        raise ValueError(f"Unsupported augmentation strategy: {augmentation!r}")

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return transforms.Compose(ops)
