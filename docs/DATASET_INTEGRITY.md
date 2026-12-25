# Dataset Integrity & Leakage Detection Report (RBN-03)

**Audit Command**: `PYTHONPATH=src python3 -m reslstm_brainnet.cli audit_main` (or `rbn-audit --dataset-root dataset --output-dir artifacts/audit`)  
**Generated Artifacts** (local `artifacts/audit/`):
- `dataset_manifest.csv`
- `duplicate_groups.csv`
- `cross_split_leakage.csv`
- `quarantine_log.csv`
- `audit_summary.json`

---

## 1. Exact & Decoded-Pixel Duplicate Verification
| Metric | Value | Notes |
|---|---:|---|
| Total files scanned | **7,023** | `Training/`: 5,712; `Testing/`: 1,311 |
| Valid decodable `.jpg` images | **7,023** | 0 corrupted files, 0 invalid extensions |
| Unique exact SHA-256 hashes | **6,726** | Matches independently reported Git blob hash count |
| Redundant exact SHA-256 copies | **297** | `7,023 - 6,726 = 297` |
| Exact SHA-256 duplicate groups | **194** | Groups with `size >= 2` |
| Exact cross-split duplicate groups | **79** | Exact match with independent Git blob check |
| `Testing/` files matching `Training/` (exact) | **103** | Exact match with independent Git blob check |
| Unique decoded-pixel SHA-256 hashes | **6,597** | Catches 129 additional JPEG re-encodings |
| Decoded-pixel duplicate groups | **300** | 189 cross-split decoded-pixel groups |

## 2. Near-Duplicate Detection & False-Positive Analysis
- **Initial Naive `dhash` Check (`Hamming <= 2`)**: Produced `16,476` candidate pairs and **41 cross-class label conflicts** (`1,673` quarantined images). Root cause: brain MRI slices have large black borders (`border_dark_frac_mean = 0.8764`, with `6,114 / 7,023` images having >80% dark border pixels), causing `8x8` difference hashes to collide on unrelated scans.
- **Two-Stage Pixel-Verified Method (Adopted)**:
  1. **Stage A (Fast Candidate Filter)**: `64-bit dhash` Hamming distance `<= 4` (`80,657` candidate pairs checked).
  2. **Stage B (Pixel Verification)**: `64x64` normalized grayscale L1 MAE `<= 0.025` **and** Pearson correlation `r >= 0.99`.
- **Verified Results**:
  - Confirmed near-duplicate pairs: **2,291**
  - Combined duplicate groups (exact + decoded + verified near-dup): **625**
  - Combined cross-split groups: **362**
  - Cross-class label conflict groups: **0** (eliminated false positives)

## 3. Image Format, Color Mode & Dimension Heterogeneity
- **Color Modes**: `RGB` (3,926), `L` grayscale (3,093), `RGBA` (3), `P` palette (1). All images are converted to `RGB` via `ImageOps.exif_transpose(im).convert("RGB")`.
- **Dimensions**: Highly heterogeneous (`512x512`: 4,742; `225x225`: 332; `630x630`: 90; `236x236`: 81; `201x251`: 58; etc.). Combined with high dark-border fraction (`0.876`), dimension/border variations across upstream sources (`Figshare`, `SARTAJ`, `Br35H`) can introduce acquisition shortcuts.
