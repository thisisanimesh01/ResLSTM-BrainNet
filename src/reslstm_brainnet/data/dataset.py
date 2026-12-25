"""PyTorch Dataset backed by verified split manifests with robust image loading."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import pandas as pd
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch.utils.data import Dataset

from reslstm_brainnet import CLASS_TO_IDX


class CorruptedImageError(RuntimeError):
    """Raised when an image cannot be decoded during training or inference."""


def load_rgb_image(path: str | Path) -> Image.Image:
    """Safely open an image, apply EXIF orientation, and convert to RGB."""
    p = Path(path)
    if not p.exists():
        raise CorruptedImageError(f"Image file does not exist: {p}")
    try:
        with Image.open(p) as im:
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CorruptedImageError(f"Failed to decode image {p}: {exc}") from exc


class ManifestImageDataset(Dataset):
    """Dataset reading samples from a split manifest DataFrame or CSV."""

    def __init__(
        self,
        manifest: pd.DataFrame | str | Path,
        dataset_root: str | Path,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    ) -> None:
        if isinstance(manifest, (str, Path)):
            self.df = pd.read_csv(manifest)
        else:
            self.df = manifest.reset_index(drop=True)

        self.dataset_root = Path(dataset_root)
        self.transform = transform

        required_cols = {"rel_path", "label"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

        unknown_labels = set(self.df["label"].unique()) - set(CLASS_TO_IDX.keys())
        if unknown_labels:
            raise ValueError(f"Manifest contains unknown labels: {sorted(unknown_labels)}")

        self.paths = [self.dataset_root / p for p in self.df["rel_path"].tolist()]
        self.labels = [CLASS_TO_IDX[lbl] for lbl in self.df["label"].tolist()]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = load_rgb_image(self.paths[idx])
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            raise RuntimeError("ManifestImageDataset requires a transform returning a Tensor.")
        return tensor, self.labels[idx]
