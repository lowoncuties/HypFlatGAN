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

Run from the repository root. Each [configuration](../configs/runs/) selects a manifest
and a data root. Resolve the manifest's `source_relpath` and `target_relpath` against that root.

| Dataset or stage | Root | Contents |
|---|---|---|
| JSRT training | `data/raw/jsrt_bone/` | Radiographs and bone-suppressed targets |
| DIV2K training | `data/raw/div2k/` | `DIV2K_train_HR/` |
| LoDoPaB-CT training | `data/raw/` | Original HDF5 shards in `interim/` and filtered back-projections in `processed/` |
| fastMRI extraction | `data/derived/fastmri_knee_train_extracted_v1/` | Original volumes |
| fastMRI training | `data/derived/fastmri_knee_development_v1/` | Prepared PNG pairs under `images/` |
| Locked tests | `data/raw/locked_test/<dataset>/data/` | Files in `data/manifests/locked_test/<dataset>/manifest.parquet` |

The splits are fixed by these manifests: JSRT fold 0 (191 training, 50 test radiographs), LoDoPaB-CT official train and validation parts for training (692 patients) and the official test part for testing (60 patients), DIV2K 800 training and 100 test images.

## 3. Source images and training

These steps apply only to the experiments that use the original images. Run from the
repository root with `src/` and the required HyperJAX source on `PYTHONPATH`.

- **JSRT** uses paired source and bone-suppressed images at the paths in the manifests.
- **LoDoPaB-CT** uses the [preparation environment](../constraints/lodopab-prep-py311.txt).
  Start from the extracted development shards, patient CSVs and `extraction_status.tsv` in
  `data/raw/interim/lodopab_ct_v1/development_hdf5/`. The extraction must exclude test data.
  Run `python -m hypergan_exp.data.lodopab_fbp` with this `--input-root`, `--backend astra_cpu`
  and `--partition train` or `--partition validation`. Use the corresponding new `--output-root`
  `data/raw/processed/lodopab_ct_v1/fbp_hann0p641_<partition>_astra_cpu_v2/`.
- **fastMRI** uses `hypergan_exp.data.fastmri_knee_extract` with `--archive`, `--receipt` and
  `--output-root`. The original receipt is a tab-separated record for `knee_singlecoil_train.tar.xz`.
  Pass the extraction root to `hypergan_exp.data.fastmri_knee_prepare --input-root` and the
  training root to `--output-root`. The [frozen manifest](manifests/fastmri_knee_development_v2/development_manifest.parquet)
  records both volume and slice hashes. The restricted locked test manifest and images are excluded.
- **Locked sets** require the original experiment freeze record. The
  `hypergan_exp.data.locked_test_datasets` command accepts `div2k` or `lodopab_ct_exploratory`
  and `--freeze`. The separate `hypergan_exp.evaluation.fastmri_locked` command also needs `--freeze`.

The training code verifies the checksums in the manifests. The [core guide](../docs/reproducibility.md)
describes the additional requirements for training and raw diagnostic extraction.

## 4. Per-run test metrics

`analysis/reproduce_paper.py` reads 160 `<run_id>_test_metrics.parquet` files from `data/metrics/` (or from the folder in `$HGC_METRICS`):
- the 87 runs of the follow-up study;
- the 30 main runs of the Euclidean generators added later (the 3 learning-rate tuning runs have validation outputs only, in `results/euclidean_baselines/`);
- the 10 runs of the paired replication on LoDoPaB-CT;
- the 20 runs of the replication on JSRT;
- the 10 runs of the down-scaling test on LoDoPaB-CT;
- two re-evaluations of original seed-1001 checkpoints (`a10eq_*`) and the original E/E seed-1001 metrics they are compared with, for the evaluator check that precedes pooling original and added seeds.

For the [full replay](../README.md) keep all archives together. To run only the core
analysis, place both tar files in `archives/` and extract them from the repository root.

```bash
mkdir -p data/metrics
tar -xf archives/per_run_test_metrics.tar -C data/metrics
tar -xf archives/per_run_test_metrics_ct_downscaling.tar -C data/metrics
(cd data/metrics && sha256sum --quiet -c ../metrics_SHA256SUMS.txt)
```

The 28 runs of the original comparison enter through the unit-level tables in `results/original_comparison/` and the per-image table `analysis/failure_modes_v1.csv.gz`.

## 5. Verification and transfer

`verification_inputs.tar.gz` contains the JSRT implementation check's 20 test metric tables,
their status files and the JSRT model and training source snapshot. Only the retained metric
file is listed in each status file's checksum map. The archive also contains six numeric CSVs
and two JSON extracts for the S5 reduction checks. Images, predictions and weights are excluded.

The [transfer guide](../transfer/README.md) describes the tuning ledger and the per-run tables.
The [preparation guide](../transfer/code/data/README.md) covers the other image sources and task measures.
