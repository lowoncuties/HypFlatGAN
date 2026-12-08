# Data

No image data are redistributed. Each dataset must be obtained from its source under its own terms.

## 1. Sources

| Dataset | Task in the paper | Source | Terms |
|---|---|---|---|
| JSRT with bone-suppressed targets (BSE-JSRT) | bone suppression | Kaggle dataset `hmchuong/xray-bone-shadow-supression` (bone-suppressed release of the JSRT database) | JSRT database terms (Japanese Society of Radiological Technology); Kaggle dataset terms |
| LoDoPaB-CT | low-dose CT reconstruction | Zenodo record 3384092 (train, validation and test parts) | CC BY 4.0 (see the record) |
| fastMRI, knee single-coil | MRI reconstruction (original comparison) | fastMRI dataset (NYU Langone Health), after registration | fastMRI data sharing agreement |
| DIV2K | natural-image control | `https://data.vision.ee.ethz.ch/cvl/DIV2K/` (DIV2K_train_HR, DIV2K_valid_HR) | DIV2K terms (research use) |

## 2. Expected layout

Paths in `configs/runs/*.yaml` are relative to the repository root:

- `data/raw/<dataset>/` — training files; every row of `data/manifests/<dataset>/*.parquet` names a file by `source_relpath` / `target_relpath` (or a shard and index for LoDoPaB-CT) with its SHA-256.
- `data/raw/locked_test/<dataset>/data/` — locked test files listed in `data/manifests/locked_test/<dataset>/manifest.parquet` (JSRT: 50 radiographs; LoDoPaB-CT: 3,553 slices of 60 patients; DIV2K: 100 images).
- `data/derived/fastmri_knee_train_extracted_v1/` — extracted fastMRI volumes listed in `data/manifests/fastmri_knee_development_v2/development_manifest.parquet`.

The splits are fixed by these manifests: JSRT fold 0 (191 training, 50 test radiographs), LoDoPaB-CT official train and validation parts for training (692 patients) and the official test part for testing (60 patients), DIV2K 800 training and 100 test images.

## 3. Preparation

- **JSRT:** unpack the Kaggle archive and place source (radiograph) and target (bone-suppressed) images at the relative paths of the manifests.
- **LoDoPaB-CT:** the generator input is a filtered back-projection of the low-dose sinogram. It is computed with `python -m hypergan_exp.data.lodopab_fbp --input-root <LoDoPaB> --output-root data/raw/lodopab_ct_exploratory --partition <train|validation|test> --backend <astra backend>`, which needs `astra-toolbox`.
- **fastMRI:** `hypergan_exp.data.fastmri_knee_extract` and `hypergan_exp.data.fastmri_knee_prepare` extract and prepare the single-coil knee volumes.
- **Locked test sets:** `python -m hypergan_exp.data.locked_test_datasets <dataset> ...` materializes the test sets listed in `data/manifests/locked_test/`.

The trainer and the evaluator check every file against the SHA-256 in the manifests and record the check in `data_integrity.json`; a mismatch stops the run.

## 4. Per-run test metrics

`analysis/reproduce_paper.py` reads 150 `<run_id>_test_metrics.parquet` files from `data/metrics/` (or from the folder in `$HGC_METRICS`):
- the 87 runs of the follow-up study;
- the 30 main runs of the Euclidean generators added later (the 3 learning-rate tuning runs have validation outputs only, in `results/euclidean_baselines/`);
- the 10 runs of the paired replication on LoDoPaB-CT;
- the 20 runs of the replication on JSRT;
- two re-evaluations of original seed-1001 checkpoints (`a10eq_*`) and the original E/E seed-1001 metrics they are compared with, for the evaluator check that precedes pooling original and added seeds.

They are produced by `scripts/evaluate.py` (Step 4 of the README) or downloaded as `per_run_test_metrics.tar` from release v1.0.0 of this repository (extract it into `data/metrics/`). `data/metrics_SHA256SUMS.txt` lists the SHA-256 of every file used for the paper; check with `cd data/metrics && sha256sum -c ../metrics_SHA256SUMS.txt`.

The 28 runs of the original comparison enter through the unit-level tables in `results/original_comparison/` and the per-image table `analysis/failure_modes_v1.csv.gz`.
