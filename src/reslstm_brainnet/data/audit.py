"""Dataset integrity audit, duplicate detection, and cross-split leakage analysis."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from reslstm_brainnet import CLASS_NAMES

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class ImageRecord:
    rel_path: str
    original_split: str
    label: str
    extension: str
    file_size: int
    sha256: str
    decoded_sha256: str | None
    dhash: str | None
    width: int | None
    height: int | None
    mode: str | None
    aspect_ratio: float | None
    border_dark_frac: float | None
    is_valid: bool
    error: str | None = None


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit difference hash (dhash) on grayscale resized image."""
    gray = ImageOps.exif_transpose(image).convert("L")
    resized = gray.resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Compute Hamming distance between two equal-length hex hashes."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def estimate_border_dark_fraction(rgb_arr: np.ndarray, border_px: int = 4, dark_thresh: int = 12) -> float:
    """Estimate fraction of near-black pixels along image borders (potential padding/frame shortcut)."""
    h, w = rgb_arr.shape[:2]
    b = min(border_px, h // 4, w // 4)
    if b <= 0:
        return 0.0
    gray = rgb_arr.mean(axis=2)
    mask = np.zeros((h, w), dtype=bool)
    mask[:b, :] = True
    mask[-b:, :] = True
    mask[:, :b] = True
    mask[:, -b:] = True
    border_vals = gray[mask]
    return float((border_vals <= dark_thresh).mean())


class UnionFind:
    """Disjoint-set structure for grouping exact, decoded, and near-duplicate images."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def scan_dataset(dataset_root: str | Path) -> list[ImageRecord]:
    """Scan Training/ and Testing/ directories and extract integrity & hash metadata."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    records: list[ImageRecord] = []
    for split_dir_name in ("Training", "Testing"):
        split_dir = root / split_dir_name
        if not split_dir.exists():
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = class_dir.name
            for img_path in sorted(class_dir.iterdir()):
                if img_path.name.startswith(".") or img_path.is_dir():
                    continue
                rel_path = img_path.relative_to(root).as_posix()
                ext = img_path.suffix.lower()
                raw_bytes = img_path.read_bytes()
                file_sha = hashlib.sha256(raw_bytes).hexdigest()
                file_size = len(raw_bytes)

                if ext not in VALID_EXTENSIONS:
                    records.append(
                        ImageRecord(
                            rel_path=rel_path,
                            original_split=split_dir_name,
                            label=label,
                            extension=ext,
                            file_size=file_size,
                            sha256=file_sha,
                            decoded_sha256=None,
                            dhash=None,
                            width=None,
                            height=None,
                            mode=None,
                            aspect_ratio=None,
                            border_dark_frac=None,
                            is_valid=False,
                            error=f"Invalid extension: {ext}",
                        )
                    )
                    continue

                try:
                    with Image.open(img_path) as im:
                        im.load()
                        orig_mode = im.mode
                        w, h = im.size
                        rgb = ImageOps.exif_transpose(im).convert("RGB")
                        rgb_arr = np.asarray(rgb, dtype=np.uint8)
                        decoded_sha = hashlib.sha256(rgb_arr.tobytes()).hexdigest()
                        dhash = compute_dhash(rgb)
                        border_dark = estimate_border_dark_fraction(rgb_arr)

                    is_known_label = label in CLASS_NAMES
                    err = None if is_known_label else f"Unexpected class label: {label}"
                    records.append(
                        ImageRecord(
                            rel_path=rel_path,
                            original_split=split_dir_name,
                            label=label,
                            extension=ext,
                            file_size=file_size,
                            sha256=file_sha,
                            decoded_sha256=decoded_sha,
                            dhash=dhash,
                            width=w,
                            height=h,
                            mode=orig_mode,
                            aspect_ratio=round(w / h, 4) if h > 0 else None,
                            border_dark_frac=round(border_dark, 4),
                            is_valid=is_known_label,
                            error=err,
                        )
                    )
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    records.append(
                        ImageRecord(
                            rel_path=rel_path,
                            original_split=split_dir_name,
                            label=label,
                            extension=ext,
                            file_size=file_size,
                            sha256=file_sha,
                            decoded_sha256=None,
                            dhash=None,
                            width=None,
                            height=None,
                            mode=None,
                            aspect_ratio=None,
                            border_dark_frac=None,
                            is_valid=False,
                            error=f"Corrupted image: {exc}",
                        )
                    )
    return records


def _load_norm_thumb(path: Path, size: int = 64) -> np.ndarray:
    """Load grayscale 64x64 float32 thumbnail in [0, 1] for pixel-level near-dup verification."""
    with Image.open(path) as im:
        gray = ImageOps.exif_transpose(im).convert("L").resize(
            (size, size), Image.Resampling.BILINEAR
        )
        return np.asarray(gray, dtype=np.float32) / 255.0


def build_duplicate_groups(
    df: pd.DataFrame,
    near_dup_hamming: int = 4,
    dataset_root: str | Path | None = None,
    near_dup_mae_thresh: float = 0.025,
    near_dup_corr_thresh: float = 0.99,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Group exact, decoded-pixel, and pixel-verified near-duplicate images."""
    valid_mask = df["is_valid"].astype(bool)
    valid_indices = df.index[valid_mask].tolist()
    uf = UnionFind(len(df))

    # 1. Exact SHA-256 and decoded-pixel duplicates
    exact_map: dict[str, list[int]] = defaultdict(list)
    decoded_map: dict[str, list[int]] = defaultdict(list)
    for idx in valid_indices:
        exact_map[df.at[idx, "sha256"]].append(idx)
        dsha = df.at[idx, "decoded_sha256"]
        if dsha:
            decoded_map[dsha].append(idx)

    for idxs in exact_map.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
    for idxs in decoded_map.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # 2. Two-stage near-duplicate detection:
    #    Stage A: dhash Hamming <= near_dup_hamming (candidate pairs)
    #    Stage B: 64x64 grayscale MAE <= near_dup_mae_thresh & Pearson r >= near_dup_corr_thresh
    candidate_pairs: list[tuple[int, int, int]] = []
    confirmed_near_pairs: list[tuple[int, int, int, float, float]] = []
    if near_dup_hamming >= 0:
        hashes_int = [int(df.at[i, "dhash"], 16) for i in valid_indices]
        arr = np.array(hashes_int, dtype=np.uint64)
        n = len(arr)
        for pos in range(n - 1):
            xors = arr[pos + 1 :] ^ arr[pos]
            xor_bytes = xors.view(np.uint8).reshape(-1, 8)
            dists = _POPCOUNT_LUT[xor_bytes].sum(axis=1)
            matches = np.where(dists <= near_dup_hamming)[0]
            i_idx = valid_indices[pos]
            for m in matches:
                j_idx = valid_indices[pos + 1 + int(m)]
                if uf.find(i_idx) == uf.find(j_idx):
                    continue
                candidate_pairs.append((i_idx, j_idx, int(dists[m])))

        if dataset_root is not None and candidate_pairs:
            root = Path(dataset_root)
            thumb_cache: dict[int, np.ndarray] = {}
            for i_idx, j_idx, dist in candidate_pairs:
                if i_idx not in thumb_cache:
                    thumb_cache[i_idx] = _load_norm_thumb(root / df.at[i_idx, "rel_path"])
                if j_idx not in thumb_cache:
                    thumb_cache[j_idx] = _load_norm_thumb(root / df.at[j_idx, "rel_path"])
                a = thumb_cache[i_idx].ravel()
                b = thumb_cache[j_idx].ravel()
                mae = float(np.mean(np.abs(a - b)))
                if mae <= near_dup_mae_thresh:
                    a_c = a - a.mean()
                    b_c = b - b.mean()
                    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
                    corr = float(np.dot(a_c, b_c) / denom) if denom > 1e-8 else 0.0
                    if corr >= near_dup_corr_thresh:
                        confirmed_near_pairs.append((i_idx, j_idx, dist, mae, corr))
                        uf.union(i_idx, j_idx)
        elif dataset_root is None:
            for i_idx, j_idx, dist in candidate_pairs:
                confirmed_near_pairs.append((i_idx, j_idx, dist, 0.0, 1.0))
                uf.union(i_idx, j_idx)

    # Assign canonical group IDs
    root_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx in valid_indices:
        root_to_indices[uf.find(idx)].append(idx)

    group_ids = [""] * len(df)
    group_sizes = [0] * len(df)
    for g_num, (_, members) in enumerate(sorted(root_to_indices.items(), key=lambda kv: kv[1][0])):
        gid = f"grp_{g_num:05d}"
        for m in members:
            group_ids[m] = gid
            group_sizes[m] = len(members)

    df = df.copy()
    df["group_id"] = group_ids
    df["group_size"] = group_sizes

    # Compute exact, decoded, and cross-split statistics
    exact_dup_groups = [idxs for idxs in exact_map.values() if len(idxs) > 1]
    exact_cross_split_groups = [
        idxs for idxs in exact_dup_groups if len(set(df.loc[idxs, "original_split"])) > 1
    ]
    exact_test_matching_train = sum(
        1
        for idxs in exact_cross_split_groups
        for i in idxs
        if df.at[i, "original_split"] == "Testing"
    )

    decoded_dup_groups = [idxs for idxs in decoded_map.values() if len(idxs) > 1]
    combined_multi_groups = [m for m in root_to_indices.values() if len(m) > 1]
    combined_cross_split = [
        m for m in combined_multi_groups if len(set(df.loc[m, "original_split"])) > 1
    ]
    label_conflict_groups = [
        m for m in combined_multi_groups if len(set(df.loc[m, "label"])) > 1
    ]

    summary = {
        "total_files": int(len(df)),
        "valid_files": int(valid_mask.sum()),
        "invalid_files": int((~valid_mask).sum()),
        "unique_exact_sha256": len(exact_map),
        "redundant_exact_copies": int(valid_mask.sum()) - len(exact_map),
        "exact_duplicate_groups": len(exact_dup_groups),
        "exact_cross_split_groups": len(exact_cross_split_groups),
        "exact_test_files_matching_train": int(exact_test_matching_train),
        "unique_decoded_sha256": len(decoded_map),
        "decoded_duplicate_groups": len(decoded_dup_groups),
        "near_dup_hamming_threshold": int(near_dup_hamming),
        "near_dup_candidates_checked": len(candidate_pairs),
        "near_dup_confirmed_pairs": len(confirmed_near_pairs),
        "combined_duplicate_groups": len(combined_multi_groups),
        "combined_cross_split_groups": len(combined_cross_split),
        "label_conflict_groups": len(label_conflict_groups),
        "label_conflict_group_ids": [df.at[m[0], "group_id"] for m in label_conflict_groups],
    }
    return df, summary


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def run_dataset_audit(
    dataset_root: str | Path,
    output_dir: str | Path,
    near_dup_hamming: int = 4,
) -> dict[str, Any]:
    """Run full dataset integrity audit and write manifest & reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    records = scan_dataset(dataset_root)
    df = pd.DataFrame([asdict(r) for r in records])
    df, dup_summary = build_duplicate_groups(
        df, near_dup_hamming=near_dup_hamming, dataset_root=dataset_root
    )

    # Quarantine log: invalid files + label-conflict groups
    conflict_gids = set(dup_summary["label_conflict_group_ids"])
    quarantine_mask = (~df["is_valid"]) | (df["group_id"].isin(conflict_gids))
    df["quarantined"] = quarantine_mask
    df["quarantine_reason"] = np.where(
        ~df["is_valid"],
        df["error"].fillna("invalid_file"),
        np.where(df["group_id"].isin(conflict_gids), "cross_class_duplicate_conflict", ""),
    )

    # Save manifest CSV
    manifest_path = out / "dataset_manifest.csv"
    df.to_csv(manifest_path, index=False)

    # Save duplicate groups report
    dup_df = df[df["group_size"] > 1].sort_values(["group_id", "original_split", "rel_path"])
    dup_df.to_csv(out / "duplicate_groups.csv", index=False)

    # Save cross-split leakage report
    cross_gids = (
        dup_df.groupby("group_id")["original_split"].nunique().loc[lambda s: s > 1].index
    )
    leak_df = dup_df[dup_df["group_id"].isin(cross_gids)]
    leak_df.to_csv(out / "cross_split_leakage.csv", index=False)

    # Save quarantine log
    quarantine_df = df[df["quarantined"]]
    quarantine_df.to_csv(out / "quarantine_log.csv", index=False)

    # Class distribution and image dimension/mode stats
    class_dist = (
        df[df["is_valid"]]
        .groupby(["original_split", "label"])
        .size()
        .unstack(fill_value=0)
        .to_dict()
    )
    mode_counts = df[df["is_valid"]]["mode"].value_counts().to_dict()
    dim_counts = (
        df[df["is_valid"]]
        .assign(dim=lambda x: x["width"].astype(str) + "x" + x["height"].astype(str))["dim"]
        .value_counts()
        .head(15)
        .to_dict()
    )

    report = {
        "dataset_root": str(Path(dataset_root).resolve()),
        "summary": dup_summary,
        "quarantined_count": int(quarantine_mask.sum()),
        "class_distribution": class_dist,
        "image_modes": mode_counts,
        "top_15_dimensions": dim_counts,
        "border_dark_frac_mean": float(df.loc[df["is_valid"], "border_dark_frac"].mean()),
        "border_dark_frac_gt_0_8_count": int(
            (df.loc[df["is_valid"], "border_dark_frac"] > 0.8).sum()
        ),
    }

    report_path = out / "audit_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
