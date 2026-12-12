# CursiveXAI-GP

**A Handwriting-Aware Quantitative Explainability Framework for Gender Prediction in Low-Resource Cursive Handwriting**

Mohammad Yasir Mudasir, Nusrat Shaheen, Basit Raza, Najmun Nisa — Department of Computer Science, COMSATS University Islamabad, Pakistan.

This repository accompanies the manuscript and provides an end-to-end code package from metadata-based dataset preparation through final figure/table generation. It combines newly reconstructed preparation/training code, available evaluation implementations, and archived numerical results. The reconstructed stages have not been verified against the original training source or historical checkpoints. It integrates CNN benchmarking, image-level bootstrap uncertainty, full-test Grad-CAM++ spatial attribution, foreground-aware metrics, structured sample selection, deletion/insertion faithfulness and baseline sensitivity.

## Main results

| Evaluation | Result |
|---|---:|
| EfficientNet-B0 validation accuracy (author-confirmed) | 97.14% |
| Test accuracy | 96.97% |
| Weighted precision / recall / F1 (rounded) | 0.9697 / 0.9697 / 0.9697 |
| Test loss | 0.1386 |
| Correct / incorrect | 5,248 / 164 |
| Image-level bootstrap 95% accuracy CI | 96.51–97.41% |
| Spatial attribution images | 5,412 |
| Foreground attribution enrichment (mean) | 5.1021 |
| Faithfulness samples | 180 |

| Ranking | White deletion ↓ | White insertion ↑ | Blur deletion ↓ | Blur insertion ↑ |
|---|---:|---:|---:|---:|
| Grad-CAM++ | 0.4469 | 0.9108 | 0.4179 | 0.9216 |
| Grad-CAM | 0.4904 | 0.8582 | 0.4735 | 0.8612 |
| Random | 0.6621 | 0.6805 | 0.6328 | 0.6464 |

![Confusion matrix](figures/efficientnet_confusion_matrix.png)

## 0. End-to-end pipeline: metadata to final evaluation

See **[the complete end-to-end guide](docs/END_TO_END_PIPELINE.md)** for metadata schema mapping, dataset preparation, preprocessing, training all six CNNs, separate held-out testing, and the final XAI pipeline. New files are clearly marked as reconstructed because the original preparation/training code was not available.

```text
00_split_from_metadata.py          # authoritative metadata; no random split
00_preprocess_images.py            # reported sequential preprocessing
00_remove_validation_from_test.py  # optional, legacy exact-copy recovery
00_audit_partitions.py             # read-only checks
00_train_cnns.py                   # six CNNs, epoch checkpoint/resume
00_evaluate_cnns.py                # separate held-out comparison
01_verify_model.py                 # original checkpoint evaluation
02_generate_gradcam_maps.py
03_generate_foreground_masks.py
04_bootstrap_evaluation.py
04_quantitative_spatial_analysis.py
05_select_structured_samples.py
06_faithfulness_evaluation.py
07_statistical_analysis.py
08_baseline_sensitivity.py
09_generate_figures_tables.py
```

Training and new comparative results are stored under `checkpoints/reconstructed_training/` (local only), not in the archived `results/`. Do not randomly repartition metadata or substitute reconstructed model weights for the original checkpoint. The original 96.97% result is historical and is not guaranteed by retraining.

## 1. Quick start: reproduce aggregate figures and tables (no dataset or model required)

Python 3.10 is recommended to match the reported training environment. From the repository root:

```bash
python -m venv .venv
```

Activate on Windows PowerShell with `.venv\Scripts\Activate.ps1`, or on Linux/macOS with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements-summary.txt
python 09_generate_figures_tables.py --summary-only --out reproduced_publication_outputs
python scripts/replay_bootstrap_from_counts.py
```

Step 9 regenerates 10 aggregate figures (PNG and SVG) and four LaTeX tables from the archived numerical results. The separate bootstrap replay uses the verified confusion matrix and the same multinomial resampling algorithm; it does not reverify individual predictions. The supplied historical results are not overwritten by the Step 9 command above.

## 2. Dataset and checkpoint for full evaluation

Obtain PHTI and its metadata directly from the original providers (Hussain et al., *IEEE Access*, 2022, DOI: `10.1109/ACCESS.2022.3216881`). Respect the applicable access and usage conditions. This repository does not distribute handwriting images or model weights. Obtain the exact trained checkpoint from the authors, if authorized. Use the original metadata assignments; do not create a new random split or reprocess already processed files.

```text
dataset/
  8. PHTI Median3x3 Processed/
    train/{female,male}/
    val/{female,male}/
    test/{female,male}/
models/
  best_model.pth
```

| Partition | Female | Male | Total |
|---|---:|---:|---:|
| Train | 12,680 | 12,578 | 25,258 |
| Validation | 2,704 | 2,708 | 5,412 |
| Test | 2,685 | 2,727 | 5,412 |

The two classes refer to dataset-provided labels. Folder spelling/order must match the verified class mapping. `00_audit_partitions.py` reports counts and SHA-256 file overlap without moving files; it is a new release utility, not the original removal script. A reconstructed optional recovery script is also included; see the end-to-end guide. Review any discrepancies before proceeding.

## 3. Run evaluation from a fresh workspace

**Do not run Steps 1–8 over the supplied archived `results/` directory.** Copy the repository to a separate private working directory, move the archived `results/` outside that working directory, and place the authorized processed images and verified checkpoint there. The scripts recreate output directories. Install a compatible CPU PyTorch/Torchvision pair (see https://pytorch.org/get-started/locally/) and the remaining packages:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip freeze > environment-local.txt
```

Requirements are compatibility dependencies, **not an exact original lockfile**; SciPy 1.15.3 is recorded in the supplied statistical summary. Keep the same environment throughout each run. The verified model is a trusted two-output EfficientNet-B0 state dictionary. Use only a checkpoint obtained from a trusted source; the optional unsafe loading fallback in Step 1 is not needed for a standard state dict.

```bash
python 00_audit_partitions.py
python 01_verify_model.py --device cpu
python 04_bootstrap_evaluation.py
python 02_generate_gradcam_maps.py
python 03_generate_foreground_masks.py
python 04_quantitative_spatial_analysis.py
python 05_select_structured_samples.py
python 06_faithfulness_evaluation.py
python 07_statistical_analysis.py
python 08_baseline_sensitivity.py
python 09_generate_figures_tables.py
```

Step 1 must reproduce the expected confusion matrix (actual rows, predicted columns, female then male): `[[2594, 91], [73, 2654]]`. Stop and investigate a mismatch. Do not change the expected matrix just to pass verification. The archived Step 1 JSON retains a historical mismatch against the old model reference; see release notes.

Steps 2, 3, 4 (spatial), 6 and 8 accept `--limit` for pilot runs and support resuming from durable local records. Run without `--limit` to finish each stage. Steps 6 and 8 accept `--batch-size` to manage CPU memory, but use consistent settings when resuming. Store several GB for the 5,412 numeric activation maps (about 6.5 GB before filesystem overhead) plus masks and outputs. Runtime depends on hardware. Checkpoint, dataset manifest, and configuration checks prevent mixing runs; if files or settings change, start fresh rather than bypassing those checks.

## 4. Repository layout

```text
CursiveXAI_GP_Quantitative_XAI/
├── 00_split_from_metadata.py         # reconstructed
├── 00_preprocess_images.py           # reconstructed
├── 00_remove_validation_from_test.py # reconstructed optional recovery
├── 00_audit_partitions.py            # new read-only helper
├── 00_train_cnns.py                  # reconstructed training
├── 00_evaluate_cnns.py               # reconstructed test evaluation
├── 01_verify_model.py                 # final-checkpoint verification
├── 02_generate_gradcam_maps.py        # full-test Grad-CAM++
├── 03_generate_foreground_masks.py    # inverse Otsu masks
├── 04_bootstrap_evaluation.py         # 10,000 resamples
├── 04_quantitative_spatial_analysis.py
├── 05_select_structured_samples.py    # 6 × 30 cases
├── 06_faithfulness_evaluation.py     # white baseline
├── 07_statistical_analysis.py
├── 08_baseline_sensitivity.py        # Gaussian baseline
├── 09_generate_figures_tables.py
├── scripts/                         # extra aggregate replay utility
├── results/                         # archived numeric results and figures
├── figures/                         # confusion matrix
├── dataset/ models/ checkpoints/    # local-only resources
├── activation_maps/ foreground_masks/ visualizations/ logs/
├── docs/                            # provenance and training configuration
├── requirements.txt
├── requirements-summary.txt
└── CITATION.cff
```

## 5. Protocol and interpretation

Grad-CAM++ targets the predicted class at EfficientNet-B0 `features[-1]`, with eigen smoothing enabled, augmentation smoothing disabled, and normalized maps (237 × 1263). Inverse Otsu masks support handwriting occupancy, span, foreground attribution ratio/enrichment, normalized entropy, and coverage at thresholds 0.3, 0.5 and 0.7. Faithfulness uses 180 extreme-confidence samples, 320 regions (8 × 40), 20 steps, and three random rankings per image; white and Gaussian blur (kernel 97 × 97, sigma 16) are replacement baselines. Statistical evaluation includes Mann–Whitney U, Cliff's delta, Spearman correlation, Friedman/Kendall's W, Wilcoxon/paired rank-biserial and Holm correction. Seed 42 is used in evaluation procedures as specified in the scripts.

These results concern image-level associations and protocol-specific perturbation faithfulness, not writer-independent generalization, calibrated confidence, or causal/intrinsically gender-specific handwriting features. The 180 cases are deliberately selected rather than a representative random sample. The study learns statistical associations with binary dataset labels; predictions are not definitive indicators of gender identity.

## 6. Release completeness and permissions

See [release notes](docs/RELEASE_NOTES.md), [training configuration](docs/training_configuration.md), and [result provenance](docs/result_provenance.json). The original metadata/schema, preprocessing and training code for all six CNNs, original Step 0 removal script, original model weights, exact evaluation environment, and some per-image result/configuration files were not available. Newly reconstructed preparation and training code is provided, with its implementation assumptions documented. The aggregate figure/table workflow is usable without those files, but full independent training/evaluation reproduction requires the missing originals. No unpublished paper PDF or raw handwriting is bundled. Four faithfulness CSVs omit image paths; the original hashes are recorded separately. Review derived data release rights before making the repository public.

The authors should approve a code license before publication. Dataset and checkpoint permissions are separate. Cite the repository and associated manuscript; update `CITATION.cff` with the final publication details when available.
