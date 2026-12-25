# Placement Readiness: Resume Bullets & Technical Interview Guide (RBN-22)

## 1. Evidence-Backed Resume Bullet Points

### AI Engineer
- Re-engineered **ResLSTM-BrainNet** (PyTorch) from a single-step `seq_len=1` ResNet50+LSTM into a spatial-token `SpatialResLSTM` operating on `49` (`7x7`) convolutional feature tokens, with automated `mps`/`cuda`/`cpu` execution and `weights_only=True` inference.
- Built a deterministic dataset integrity pipeline (`SHA-256`, decoded-pixel hashing, and two-stage `dhash` + `64x64` MAE/Pearson verification) that uncovered 297 exact duplicate copies and 79 cross-split duplicate groups across 7,023 brain MRI scans.
- Implemented validation-only temperature scaling calibration, selective confidence abstention, and aligned `register_full_backward_hook` Grad-CAM attributions in an interactive Streamlit research demo.

### Machine Learning Engineer
- Eliminated train/test data leakage by replacing an unseeded `random_split` + leaked `Testing/` folder (103 overlapping test files) with a deterministic, duplicate-group-isolated `70/15/15` stratified split (`4,617` / `990` / `990` unique-pixel images).
- Engineered a configurable YAML-driven training pipeline featuring two-stage transfer learning (frozen backbone -> differential-LR `AdamW` fine-tuning), cosine annealing, class-weighted cross-entropy, early stopping on `val_macro_f1`, and resumable checkpointing.
- Optimized training and inference for Apple Silicon M1 (8 GB unified memory) via MPS acceleration, `num_workers=0` memory safety, and latency/throughput benchmarking.

### Computer Vision Engineer
- Identified and resolved two critical CV defects: (1) `AdaptiveAvgPool2d((1,1))` collapsing spatial features before LSTM, and (2) Grad-CAM `224x224` overlays misaligned against original image resolutions.
- Designed a `SpatialResLSTM` / `SpatialResBiLSTM` head (`1x1` Conv + BatchNorm + GELU + learnable `49x256` spatial positional embeddings + sequence pooling) and benchmarked it against a scratch CNN, ResNet50-GAP, and legacy single-step LSTM.
- Standardized ImageNet preprocessing and conservative MRI-safe augmentations (`RandomHorizontalFlip`, `±10°` rotation, mild `ColorJitter`, avoiding vertical flips to preserve anatomical orientation).

### Data Scientist
- Audited 7,023 MRI images across 4 classes (`glioma`, `meningioma`, `notumor`, `pituitary`), diagnosing dark-border `dhash` collisions (`border_dark_frac_mean = 0.8764`, 41 naive cross-class conflicts) and eliminating false positives via pixel-level correlation verification (`0` conflicts).
- Implemented comprehensive multiclass evaluation (`accuracy`, `balanced_accuracy`, macro/weighted `F1`, one-vs-rest sensitivity/specificity, probability-based `ROC-AUC`/`PR-AUC`, and 1,000-sample bootstrap 95% CIs) alongside ECE/NLL/Brier calibration metrics.
- Documented dataset provenance (`Figshare`, `SARTAJ`, `Br35H`), missing patient IDs, and acquisition shortcut risks in formal Dataset and Model Cards.

### Research Engineer
- Conducted controlled baseline and ablation studies comparing majority-class, scratch CNN, ResNet50-GAP, legacy `seq_len=1` LSTM, spatial-token LSTM, and spatial-token BiLSTM under identical leakage-free splits and training budgets.
- Enforced strict experimental hygiene: isolated test set evaluated only after validation-only model selection and temperature fitting, with full provenance (`git_sha`, `split_summary_sha256`, `best_checkpoint_sha256`).
- Authored 13 structured research and engineering documents (`BASELINE_RESEARCH_AUDIT.md`, `DATASET_CARD.md`, `MODEL_CARD.md`, `ABLATION_STUDY.md`, `FINAL_RESEARCH_AUDIT.md`, etc.).

### Software Engineer (ML Specialization)
- Refactored ad-hoc scripts (with broken 3-arg plotting calls and tracked `.pyc` bytecode) into an installable `src/reslstm_brainnet` Python package with `pyproject.toml`, CLI entrypoints, and backward-compatible `scripts/` fixes.
- Built a `pytest` suite (12 unit/integration tests using synthetic fixtures with zero external weight or dataset downloads) and a GitHub Actions CI workflow running `ruff` static checks and `pytest`.

---

## 2. Project-Specific Technical Interview Questions & Answers (32 Q&As)

1. **Q: Why does ResNet50 use residual connections, and why is it suitable as a backbone here?**  
   **A:** Residual skip connections (`y = F(x) + x`) allow gradients to flow directly through identity mappings, mitigating vanishing gradients in 50-layer networks. Pretrained ResNet50 provides strong hierarchical edge, texture, and structural representations that transfer well to 2D MRI slices when fine-tuned carefully.

2. **Q: Why did the original `ModelBrain` LSTM have limited sequential modeling capacity?**  
   **A:** `list(resnet.children())[:-1]` retained `AdaptiveAvgPool2d((1, 1))`, collapsing the `(B, 2048, 7, 7)` feature map to `(B, 2048, 1, 1)`. Calling `.unsqueeze(1)` produced a sequence of length `1`, so the 2-layer LSTM had only a single timestep and could not model spatial relationships across regions.

3. **Q: How does `SpatialResLSTM` fix this limitation?**  
   **A:** We slice ResNet50 at `[:-2]` to retain the `(B, 2048, 7, 7)` feature map, apply a `1x1` Conv + BatchNorm + GELU projection to `(B, 256, 7, 7)`, flatten in row-major order into `49` spatial tokens `(B, 49, 256)`, add learnable positional embeddings, and pass the 49-token sequence through an LSTM/BiLSTM with mean sequence pooling.

4. **Q: Do the 49 tokens in `SpatialResLSTM` represent temporal MRI slices?**  
   **A:** No. Each input is a single 2D MRI image; the 49 tokens represent a `7x7` grid of spatial receptive-field patches within that single slice.

5. **Q: How do LSTM gates work, and why might an LSTM help or not help on 2D spatial tokens?**  
   **A:** An LSTM uses forget (`f_t`), input (`i_t`), and output (`o_t`) sigmoid gates plus a `tanh` candidate cell state to selectively retain or discard information across steps. On 2D spatial tokens, row-major ordering imposes an artificial 1D scan order; therefore, a BiLSTM or standard global pooling CNN can perform similarly or better, which is why we test both empirically rather than assuming the hybrid wins.

6. **Q: What transfer learning schedule did you use and why?**  
   **A:** Two-stage training: 2 frozen-backbone epochs (`head_lr=3e-4`) so randomly initialized projection/LSTM/head layers stabilize before updating pretrained ResNet50 weights, followed by unfreezing with differential learning rates (`backbone_lr=5e-5`, `head_lr=3e-4`) and `AdamW` (`weight_decay=1e-4`).

7. **Q: Why did you replace `Normalize([0.5]*3, [0.5]*3)` with ImageNet mean/std?**  
   **A:** `ResNet50_Weights.DEFAULT` was pretrained on ImageNet normalized with `mean=[0.485, 0.456, 0.406]` and `std=[0.229, 0.224, 0.225]`. Matching pretraining statistics avoids feature distribution shift during transfer learning, while `[0.5, 0.5, 0.5]` is preserved only for evaluating the legacy checkpoint.

8. **Q: What data leakage existed in the original repository?**  
   **A:** Out of 7,023 total images (`5,712` Training, `1,311` Testing), SHA-256 auditing confirmed `297` redundant exact copies (`6,726` unique), `194` exact duplicate groups, `79` exact cross-split groups, and `103` test files byte-for-byte identical to training files. Additionally, `train.py` used unseeded `random_split` without grouping.

9. **Q: Why did naive `dhash` (`Hamming <= 2`) fail during near-duplicate detection?**  
   **A:** Brain MRI slices have large black borders (`border_dark_frac_mean = 0.8764`), causing `8x8` difference hashes to collide on unrelated scans and creating 41 false cross-class label conflicts. Adding a second verification stage (`64x64` grayscale L1 MAE `<= 0.025` and Pearson `r >= 0.99`) reduced cross-class conflicts to `0`.

10. **Q: Why can't you claim patient-level independence even after deduplication?**  
    **A:** The `.jpg` files contain no DICOM headers or verified patient IDs. Multiple distinct MRI slices from the same patient can still exist across splits, so our grouped split is an internal leakage-controlled holdout, not patient-disjoint clinical validation.

11. **Q: How does your grouped splitting guarantee zero leakage?**  
    **A:** Exact-pixel duplicates (`decoded_sha256`) are deduplicated to 1 representative (`6,597` images), connected components of near-duplicates form `5,724` `group_id`s, and each `group_id` is assigned atomically to `train`/`val`/`test` (`4,617`/`990`/`990`) with automated assertions verifying zero group, SHA-256, and decoded-pixel overlap.

12. **Q: Why is `CrossEntropyLoss` with optional class weights used?**  
    **A:** Multiclass cross-entropy penalizes `-log(p_y)` for the true class `y`. Since `notumor` has more samples than `glioma`/`meningioma`, inverse-frequency class weights (`total / (C * count_c)`) prevent the loss from being dominated by the majority class.

13. **Q: What is the difference between Macro F1 and Weighted F1?**  
    **A:** Macro F1 averages per-class F1 scores equally regardless of class support, making minority-class errors clearly visible. Weighted F1 weights each class's F1 by its support, which can mask poor performance on smaller classes.

14. **Q: How do you compute multiclass ROC-AUC and PR-AUC, and what was a common bug to avoid?**  
    **A:** We compute one-vs-rest `roc_auc_score` and `average_precision_score` using continuous softmax probabilities (`probs[:, c]`), never hard predicted class IDs (`argmax`), and return `None` safely if a class is absent in a slice.

15. **Q: What is Expected Calibration Error (ECE), and how did you calibrate the model?**  
    **A:** ECE measures the weighted average absolute difference between predicted confidence and empirical accuracy across probability bins (15 bins). We fit a single scalar temperature `T > 0` by minimizing NLL on **validation logits only**, then evaluate `softmax(logits / T)` on the isolated test set.

16. **Q: Why must temperature scaling be fitted on validation data, not test data?**  
    **A:** Fitting `T` on test data leaks test label information into the calibration parameter and produces optimistically biased NLL/ECE estimates.

17. **Q: How does selective prediction with abstention work in your inference/demo pipeline?**  
    **A:** If `max(probs) < abstention_threshold`, the predictor outputs `ABSTAIN` instead of forcing a 4-way classification, allowing high-uncertainty inputs to be flagged for human review.

18. **Q: What bugs did you fix in Grad-CAM?**  
    **A:** Replaced deprecated `register_backward_hook` with `register_full_backward_hook`, added `try/finally` hook cleanup, verified non-zero gradient norms, and resized the normalized `[0, 1]` CAM to the original image's `(width, height)` instead of hardcoding `224x224` over an unresized image.

19. **Q: Can Grad-CAM prove tumor segmentation or clinical reasoning?**  
    **A:** No. Grad-CAM is a coarse (`7x7` upsampled) gradient-weighted feature attribution map; without ground-truth tumor segmentation masks and radiologist evaluation, it cannot be claimed to delineate true tumor boundaries.

20. **Q: Why did you choose `num_workers=0` and `batch_size=16` on Apple M1 (8 GB)?**  
    **A:** On macOS with 8 GB unified memory, multi-process `DataLoader` workers (`spawn`) duplicate memory overhead and risk OOM/swap thrashing. `num_workers=0` with `batch_size=16` keeps memory footprint predictable while utilizing MPS GPU acceleration.

21. **Q: What security risk exists with `torch.load(path)` and how did you fix it?**  
    **A:** Standard `torch.load` uses Python's `pickle`, which can execute arbitrary code from untrusted files. We save pure `state_dict` weights in `best_model.pt` and load them with `weights_only=True`, storing metadata separately in `experiment_metadata.json`.

22. **Q: Why did you prevent `ModelBrain` from downloading `ResNet50_Weights.DEFAULT` during evaluation?**  
    **A:** When loading a trained checkpoint, all weights are overwritten by `load_state_dict`. Setting `pretrained=False` during inference/evaluation avoids unnecessary 98 MB network downloads and enables offline/CI execution.

23. **Q: What was the bug in `scripts/evaluate.py`?**  
    **A:** `scripts/evaluate.py` called `plot_confusion_matrix(y_true, y_pred, classes)` and `plot_performance(y_true, y_pred, classes)` with 3 arguments, whereas `scripts/utils.py` defined them to accept `(cm, classes)` and `(report_dict, classes)` (2 arguments), causing a `TypeError`.

24. **Q: How do you ensure reproducibility across training runs?**  
    **A:** We fix Python, NumPy, PyTorch, and MPS seeds (`seed_everything`), save deterministic split CSVs with SHA-256 checksums, log `git_sha`, `split_summary_sha256`, `best_checkpoint_sha256`, config YAML, and per-epoch history in `experiment_metadata.json`.

25. **Q: How did you structure automated testing in CI without needing the 7,023-image dataset?**  
    **A:** `tests/` generates small synthetic RGB/grayscale images in `tmp_path`, tests audit/duplicate detection, split determinism and isolation, `SpatialResLSTM` `(B, 49, D)` token shapes, finite gradients, a 1-epoch `LightweightCNN` training + `BrainMRIPredictor` roundtrip, metrics, calibration, and Grad-CAM hook cleanup.

26. **Q: What is the difference between `Balanced Accuracy` and standard `Accuracy`?**  
    **A:** Balanced accuracy is the unweighted mean of per-class recalls (sensitivities), giving equal importance to every class regardless of class frequency.

27. **Q: What is the Brier Score?**  
    **A:** Multiclass Brier score is the mean squared error between predicted probability vectors and one-hot ground-truth vectors (`sum_c (p_c - y_c)^2`), measuring both discrimination and calibration.

28. **Q: Why did you avoid vertical flips in MRI data augmentation?**  
    **A:** Vertical flipping inverts superior-inferior anatomical orientation, which is unrealistic for standard axial/coronal/sagittal brain MRI views, whereas mild rotation (`±10°`), horizontal flip, and subtle brightness/contrast jitter preserve plausible anatomy.

29. **Q: What is an "acquisition shortcut" in this dataset?**  
    **A:** Because `notumor` comes largely from Br35H while tumor classes come from Figshare/SARTAJ, differences in image resolution, JPEG compression, or black-border padding (`border_dark_frac`) can let a CNN exploit source-dataset artifacts rather than tumor pathology.

30. **Q: How do you compute one-vs-rest specificity from a multiclass confusion matrix?**  
    **A:** For class `i`, `TP = cm[i,i]`, `FN = row_sum[i] - TP`, `FP = col_sum[i] - TP`, `TN = total - TP - FN - FP`, and `specificity = TN / (TN + FP)`.

31. **Q: Why is `AdamW` preferred over standard `Adam` with L2 regularization?**  
    **A:** `AdamW` decouples weight decay from the adaptive gradient moment updates, applying true L2 weight shrinkage rather than scaling it by the adaptive learning rate denominator.

32. **Q: What is the most important limitation before any clinical deployment?**  
    **A:** Lack of verified patient-level splits, lack of multi-site/scanner external validation, lossy 2D `.jpg` inputs instead of 3D DICOM volumes, and unverified regulatory/clinical calibration. The system is strictly for research and education.
