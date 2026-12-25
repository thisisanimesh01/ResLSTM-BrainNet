# Dataset Card: Brain Tumor MRI Dataset (Local Copy)

## 1. Dataset Summary
- **Local Directory**: `dataset/` (`Training/` and `Testing/`)
- **Total Files**: 7,023 `.jpg` images (5,712 in `Training/`, 1,311 in `Testing/`)
- **Classes (4)**: `glioma`, `meningioma`, `notumor`, `pituitary`
- **Task**: Multi-class 2D brain MRI slice classification

## 2. Provenance & Source Composition
Based on the directory structure, class names, and exact sample counts (5,712 training / 1,311 testing), this dataset corresponds to the widely distributed Kaggle **Brain Tumor MRI Dataset** curated by Masoud Nickparvar, which combines three upstream public datasets:
1. **Figshare Brain Tumor Dataset** (Cheng et al.) — T1-weighted contrast-enhanced MRI slices (glioma, meningioma, pituitary).
2. **SARTAJ Brain Tumor Classification Dataset** — multi-class MRI slices (some glioma samples were reportedly replaced from Figshare due to labeling issues in the original SARTAJ release).
3. **Br35H Brain Tumor Detection Dataset** — primary source for `notumor` (and some tumor) slices.

## 3. Licensing & Redistribution Status
- **Status**: **UNCERTAIN / MIXED UPSTREAM LICENSES**.
- While the Figshare Brain Tumor Dataset (Cheng et al.) is published under **CC BY 4.0**, the combined Kaggle bundle aggregates SARTAJ and Br35H whose upstream redistribution terms vary or are not explicitly verified in local repository files.
- **Repository Policy**: No license file or provenance manifest was included with `dataset/` in the baseline commit. New raw images are excluded from future Git commits, and no external redistribution is performed.
- **Owner Action Required**: The repository owner should verify upstream redistribution permissions for all three source datasets and decide whether to retain or remove `dataset/` from historical Git tracking in a separate maintenance action.

## 4. Collection Methodology & Image Format Limitations
- **Format**: Standard 2D `.jpg` images (lossy JPEG compression), not clinical DICOM/NIfTI volumes.
- **Metadata**: No DICOM headers, scanner parameters (field strength, TE/TR, slice thickness), MRI sequence tags (T1/T1c/T2/FLAIR), or acquisition site identifiers are present.
- **Patient Identifiers**: **UNAVAILABLE**. Filenames (e.g., `Tr-gl_0010.jpg`, `Te-glTr_0000.jpg`) do not contain verified patient IDs. Multiple slices from the same patient may exist across the dataset.
- **Consequence**: **Patient-level independence cannot be guaranteed.** Even after removing exact and near-duplicate images, multiple distinct slices from the same subject may remain across train/validation/test splits.

## 5. Class Definitions
| Class | Description | Original `Training/` | Original `Testing/` | Total |
|---|---|---:|---:|---:|
| `glioma` | Glioma tumor MRI slices | 1,321 | 300 | 1,621 |
| `meningioma` | Meningioma tumor MRI slices | 1,339 | 306 | 1,645 |
| `notumor` | Non-tumor brain MRI slices | 1,595 | 405 | 2,000 |
| `pituitary` | Pituitary tumor MRI slices | 1,457 | 300 | 1,757 |
| **Total** | | **5,712** | **1,311** | **7,023** |

## 6. Ethical & Clinical Limitations
- Not suitable for clinical diagnosis, triage, or treatment planning.
- Heterogeneous image dimensions, borders, and contrast profiles across the 3 upstream sources can introduce **dataset/acquisition shortcuts** (e.g., `notumor` predominantly sourced from Br35H vs tumor classes from Figshare/SARTAJ).
