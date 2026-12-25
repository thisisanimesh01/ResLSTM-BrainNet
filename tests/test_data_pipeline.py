"""Tests for dataset audit, duplicate detection, deterministic grouped splitting, and transforms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from reslstm_brainnet import CLASS_NAMES, CLASS_TO_IDX
from reslstm_brainnet.data.audit import run_dataset_audit
from reslstm_brainnet.data.dataset import CorruptedImageError, load_rgb_image
from reslstm_brainnet.data.splitting import create_grouped_splits
from reslstm_brainnet.data.transforms import build_eval_transform, build_train_transform


def _make_synthetic_dataset(root: Path) -> None:
    rng = np.random.default_rng(123)
    for split, per_class in (("Training", 8), ("Testing", 3)):
        for c_idx, cname in enumerate(CLASS_NAMES):
            cdir = root / split / cname
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                # Add class-specific corner patch so images are distinct
                arr[:16, :16, c_idx % 3] = 250
                Image.fromarray(arr).save(cdir / f"{split[:2]}_{cname}_{i}.jpg")

    # Inject 1 exact cross-split duplicate
    src = root / "Training" / "glioma" / "Tr_glioma_0.jpg"
    dup = root / "Testing" / "glioma" / "Te_glioma_dup.jpg"
    dup.write_bytes(src.read_bytes())

    # Inject 1 corrupted file
    (root / "Training" / "notumor" / "corrupted.jpg").write_bytes(b"not-a-valid-jpeg")


def test_audit_and_grouped_split_isolation(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    _make_synthetic_dataset(ds_root)

    audit_dir = tmp_path / "audit"
    report = run_dataset_audit(ds_root, audit_dir, near_dup_hamming=2)

    assert report["summary"]["total_files"] == 46  # 32 + 12 + 1 dup + 1 corrupt
    assert report["summary"]["invalid_files"] == 1
    assert report["summary"]["exact_cross_split_groups"] >= 1
    assert report["summary"]["exact_test_files_matching_train"] >= 1

    split_dir_a = tmp_path / "splits_a"
    split_dir_b = tmp_path / "splits_b"
    s_a = create_grouped_splits(audit_dir / "dataset_manifest.csv", split_dir_a, seed=42)
    s_b = create_grouped_splits(audit_dir / "dataset_manifest.csv", split_dir_b, seed=42)

    assert s_a["leakage_checks_passed"] is True
    assert s_a["split_checksums"] == s_b["split_checksums"]
    assert s_a["counts"]["train"]["total"] + s_a["counts"]["val"]["total"] + s_a["counts"]["test"]["total"] == 44


def test_transforms_and_invalid_image_handling(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("L", (100, 80), color=128).save(img_path)

    rgb = load_rgb_image(img_path)
    assert rgb.mode == "RGB"

    train_tf = build_train_transform(image_size=224, normalization="imagenet", augmentation="mri_safe")
    eval_tf = build_eval_transform(image_size=224, normalization="imagenet")

    t1 = train_tf(rgb)
    t2 = eval_tf(rgb)
    assert t1.shape == (3, 224, 224)
    assert t2.shape == (3, 224, 224)
    assert t1.dtype == torch.float32
    assert CLASS_TO_IDX["glioma"] == 0

    bad_path = tmp_path / "bad.jpg"
    bad_path.write_bytes(b"corrupt")
    with pytest.raises(CorruptedImageError):
        load_rgb_image(bad_path)
