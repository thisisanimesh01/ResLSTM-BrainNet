"""Deterministic, stratified, duplicate-group-isolated dataset splitting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from reslstm_brainnet import CLASS_NAMES


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assign_groups_stratified(
    groups_df: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, str]:
    """Deterministically assign each group_id to train/val/test preserving class proportions."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    rng = np.random.default_rng(seed)
    split_names = ("train", "val", "test")

    # Compute target counts per class per split
    class_totals = groups_df.groupby("label")["size"].sum().to_dict()
    targets = {
        s: {c: class_totals.get(c, 0) * r for c in CLASS_NAMES}
        for s, r in zip(split_names, ratios)
    }
    current = {s: {c: 0 for c in CLASS_NAMES} for s in split_names}

    # Shuffle groups deterministically, then sort larger groups first for balanced bin-packing
    shuffled = groups_df.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).copy()
    shuffled = shuffled.sort_values("size", ascending=False, kind="mergesort")

    group_to_split: dict[str, str] = {}
    for _, row in shuffled.iterrows():
        gid = row["group_id"]
        lbl = row["label"]
        sz = int(row["size"])

        # Choose split with largest remaining capacity for this class (normalized by target)
        best_split = max(
            split_names,
            key=lambda s: (targets[s][lbl] - current[s][lbl]) / max(targets[s][lbl], 1.0),
        )
        group_to_split[gid] = best_split
        current[best_split][lbl] += sz

    return group_to_split


def create_grouped_splits(
    manifest_csv: str | Path,
    output_dir: str | Path,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    deduplicate_exact_pixels: bool = True,
) -> dict[str, Any]:
    """Create leakage-free train/val/test CSV manifests from dataset_manifest.csv."""
    manifest_path = Path(manifest_csv)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    df = df[(df["is_valid"].astype(bool)) & (~df["quarantined"].astype(bool))].copy()

    # Sort deterministically before deduplication
    df = df.sort_values(["rel_path"]).reset_index(drop=True)
    before_dedup = len(df)
    if deduplicate_exact_pixels:
        df = df.drop_duplicates(subset=["decoded_sha256"], keep="first").reset_index(drop=True)
    after_dedup = len(df)

    # Verify each group_id has a single label
    grp_label_nunique = df.groupby("group_id")["label"].nunique()
    if (grp_label_nunique > 1).any():
        bad = grp_label_nunique[grp_label_nunique > 1].index.tolist()
        raise ValueError(f"Groups with conflicting labels cannot be split: {bad}")

    groups_df = (
        df.groupby("group_id", as_index=False)
        .agg(label=("label", "first"), size=("rel_path", "count"))
    )
    group_to_split = _assign_groups_stratified(groups_df, ratios=ratios, seed=seed)
    df["split"] = df["group_id"].map(group_to_split)

    # Verify zero group overlap and zero sha256/decoded_sha256 overlap
    splits = {s: df[df["split"] == s].sort_values("rel_path").reset_index(drop=True) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        g_overlap = set(splits[a]["group_id"]) & set(splits[b]["group_id"])
        s_overlap = set(splits[a]["sha256"]) & set(splits[b]["sha256"])
        d_overlap = set(splits[a]["decoded_sha256"]) & set(splits[b]["decoded_sha256"])
        if g_overlap or s_overlap or d_overlap:
            raise AssertionError(
                f"Leakage detected between {a} and {b}: "
                f"groups={len(g_overlap)}, sha={len(s_overlap)}, decoded={len(d_overlap)}"
            )

    checksums: dict[str, str] = {}
    counts: dict[str, dict[str, int]] = {}
    for s, sdf in splits.items():
        p = out / f"{s}.csv"
        csv_text = sdf.to_csv(index=False)
        p.write_text(csv_text, encoding="utf-8")
        checksums[f"{s}.csv"] = _sha256_text(csv_text)
        cls_counts = sdf["label"].value_counts().to_dict()
        counts[s] = {c: int(cls_counts.get(c, 0)) for c in CLASS_NAMES}
        counts[s]["total"] = int(len(sdf))

    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    summary = {
        "version": "1.0.0",
        "seed": int(seed),
        "ratios": list(ratios),
        "deduplicate_exact_pixels": bool(deduplicate_exact_pixels),
        "samples_before_exact_pixel_dedup": int(before_dedup),
        "samples_after_exact_pixel_dedup": int(after_dedup),
        "unique_groups": int(len(groups_df)),
        "manifest_sha256": manifest_sha,
        "split_checksums": checksums,
        "counts": counts,
        "patient_level_independence": "UNKNOWN — source images lack verified patient identifiers.",
        "leakage_checks_passed": True,
    }
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
