# Does noise robustness in a hyperbolic U-Net require curvature?

This repository (HypFlatGAN) contains the source code, run configurations, protocol records, derived results and analysis scripts associated with the manuscript:

Lukáš Jochymek, Markéta Vašinková and Petr Gajdoš (VSB – Technical University of Ostrava)
**Does noise robustness in a hyperbolic U-Net require curvature?**
(2026)

An earlier version of the manuscript is arXiv:2612.13061, "Does Curvature Make a Hyperbolic GAN Generator Robust to Noise?". Section, table and figure numbers in this repository follow the current manuscript.

---

## 1. Overview

A Poincaré-ball U-Net generator (HNN++ layers) in a conditional GAN withstood unseen Gaussian noise on chest-radiograph bone suppression (JSRT) and low-dose CT (LoDoPaB-CT), where an architecturally matched Euclidean generator mostly collapsed. The study asks whether curvature causes this robustness.

The generator is rewritten exactly as a network of ordinary convolutions with a curvature knob R (curvature c = 0.1R², feature radius m = R). R = 1 is the hyperbolic generator (arm C1); R = 0 is a flat network with the Euclidean function class that keeps the hyperbolic parameterization and initialization (arm C0). Further arms:
- remove the three layer properties (bias tie, feature down-scaling, calibrated initialization), alone and in every combination;
- add noise augmentation, drop the adversarial loss, or set the knob to R = 0.5 or R = 2;
- change the Euclidean generator: affine layer normalization, a standard U-Net with a residual output and a tuned learning rate, and the Euclidean generator with only the feature down-scaling or only the calibrated initialization;
- repeat the low-dose CT comparison of C0 with C1 as a paired replication on five new seeds, with its seeds, rule and analysis script fixed before its runs;
- repeat C0, C1, E/E and E/E with the feature down-scaling on bone suppression as a replication on five new seeds, the same in all four arms, with its seeds, rules and analysis script fixed before its runs;
- test the feature down-scaling on low-dose CT: E/E and E/E with the feature down-scaling on the five seeds of the paired replication, whose C0 and C1 runs serve as references, with its seeds, rules and analysis script fixed before its runs.

A transfer study then tests the feature down-scaling, its dependence on the normalization, and the curvature knob on four further datasets (two low-dose CT sets, brain MRI and synthetic radiographs), in NAFNet and in the U-Net. It is a PyTorch implementation on the publicly available HypTorch library, with predictions, decision rules and analysis script fixed before its runs (`transfer/`).

| Study | Completed runs | Records |
|---|---:|---|
| Original comparison | 28 | `results/original_comparison/` |
| Follow-up controls and ablations | 87 | `analysis/r1_controls/` |
| Euclidean generators added later, including three learning-rate tuning runs | 33 | `analysis/euclidean_baselines/` |
| Paired replication on low-dose CT, replication on bone suppression, down-scaling test on low-dose CT | 10 + 20 + 10 | `configs/RUNS.csv` |
| Implementation check of the transfer study on JSRT (PyTorch) | 20 | `transfer/results/implementation_check/` |
| Learning-rate selection of the transfer study | 146 | `transfer/results/lr_selection.csv` |
| Transfer study | 200 | `transfer/results/fixed_analysis/`, `transfer/results/all_seeds_sensitivity/` |
| **Total** | **554** | |

The repository reproduces:
- every statistical result, every generated table and the result figures of the paper from the archived per-run measurements, on a CPU and with one command (Section 5, Step 1). The replay compares its output with the files stored here and stops at the first difference; it includes the negative results and the criteria that the paper reports as not met;
- the numerical checks of Propositions 1–3 and Corollary S1;
- the fixed analysis of the transfer study and its all-seed sensitivity analysis, with its tables and figures;
- the 188 training runs of the original implementation from their configurations. Training and evaluation of these runs need HyperJAX, the authors' hyperbolic-layer library, which is not distributed (Section 3). Of the 188 runs, 185 were evaluated on the test set, 17 are invalid by the validity rule, and 168 enter the analyses;
- the runs of the transfer study from generated configurations, with PyTorch and the publicly available HypTorch library, without HyperJAX (`transfer/README.md`).

---

## 2. Datasets

Four public datasets are used by the runs in `configs/`; none is redistributed here.

- **JSRT** chest radiographs with the bone-suppressed (BSE-JSRT) release: bone suppression, 191 training and 50 test radiographs (fold 0).
- **LoDoPaB-CT**: low-dose CT reconstruction, 692 training and 60 test patients.
- **fastMRI** (knee, single-coil): undersampled MRI reconstruction (original comparison only).
- **DIV2K**: natural-image restoration control (trained with noise).

`data/README.md` gives the sources, terms of use and preparation steps. The exact training and test splits, with a SHA-256 for every file, are in `data/manifests/`.

The transfer study adds the Mayo low-dose CT collection, M4Raw, ct2xr and SZCH-X-Rays; `transfer/README.md` gives their sources and terms.

---

## 3. System Requirements

- **Results from the archived measurements (Section 5, Steps 1–3):** Linux x86-64, Bash, GNU coreutils, tar, diff and [uv](https://docs.astral.sh/uv/). CPU only. The first run downloads the pinned Python environments, including CPU PyTorch. No GPU, source images or HyperJAX are needed.
- **Training and evaluation of the original implementation (Step 4):** Python 3.11, one NVIDIA GPU (the paper used RTX A6000, 48 GB), CUDA 12 and the packages in `requirements.txt` (JAX 0.5.3; exact versions in `constraints/`). The trainers stop without a CUDA device. These runs also need HyperJAX (base commit `e6bf3aa`), which is not included in this repository; `docs/reproducibility.md` (Sections 1–3) records its source hash and the further inputs of the original runs.
- **Training and evaluation of the transfer study (Step 5):** its own environment with PyTorch 2.4, CUDA 12.1 and HypTorch (`transfer/README.md`).

```bash
git clone https://github.com/lowoncuties/HypFlatGAN.git && cd HypFlatGAN
```

---

## 4. Repository Structure

- `reproduce.sh` — rebuilds all quantitative results from the release archives and compares them with the stored files
- `src/hypergan_exp/` — generator and discriminator construction, the reduced form with the curvature knob (`models/reduced_form.py`), the Euclidean generator options (`models/euclidean_affine.py`, `models/euclidean_controls.py`), trainers, evaluator and data preparation
- `configs/runs/` — the resolved configuration of each of the 188 runs; `configs/RUNS.csv` maps run → arm → dataset → seed → trainer
- `scripts/` — `train.py` and `evaluate.py`
- `constraints/` — exact package versions of the training environments
- `data/` — data guide, split manifests, checksums of the release archives and of the per-run test metrics
- `analysis/` — statistical analyses (one folder per group of analyses) and their result tables; `analysis/reproduce_paper.py` runs them all; `analysis/reduction/` holds the numerical checks of the reduction
- `results/` — unit-level metrics and effects of the 28-model comparison (`original_comparison/`), the learning-rate selection record of the standard U-Net (`euclidean_baselines/`), and the summaries of the numerical checks (`reduction.csv`, `reduction_60.json`, `reduction_120.json`)
- `figures/`, `tables/` — generators and outputs of the paper's result figures and of its generated tables (main text and supplement)
- `tests/` — checks of the registry, the measurements and the analysis inputs (`test_reproduction.py`), and of the reduction and the generator options
- `docs/` — reproducibility notes (`reproducibility.md`), the protocol records of every block of runs and the history of the study (`protocol/`)
- `transfer/` — the transfer study: code, protocol records, analysis, results, and its tables and figures (`transfer/README.md`)

---

## 5. Reproducing the Experiments

### Step 1 – Reproduce all results from the archived measurements

Download these four files into one folder, for example `archives/`, and leave them as downloaded.

| Release | File | Contents |
|---|---|---|
| [v1.0.0](https://github.com/lowoncuties/HypFlatGAN/releases/tag/v1.0.0) | `per_run_test_metrics.tar` | 150 per-run metric files of the core experiments |
| [v1.1.0](https://github.com/lowoncuties/HypFlatGAN/releases) | `per_run_test_metrics_ct_downscaling.tar` | 10 metric files of the down-scaling test on low-dose CT |
| v1.1.0 | `transfer_run_tables.tar.gz` | 1,004 per-run, tuning and timing files of the transfer study |
| v1.1.0 | `verification_inputs.tar.gz` | metric tables of the implementation check on JSRT and the measurements behind Supplementary Table S5 |

```bash
bash reproduce.sh archives
```

The script checks the archives against `data/archives.sha256`, builds in a temporary folder (set `TMPDIR` to choose the disk), compares every output with the stored file and stops at the first difference. It leaves the checkout unchanged and takes about 25 minutes once the environments are downloaded.

### Step 2 – Run the checks that need no archives

```bash
uv run --isolated --python 3.11.16 --with-requirements requirements-analysis.txt --with pytest==8.3.3 python -m pytest -q tests/test_reproduction.py
```

`tests/test_reduction.py` and `tests/test_generator_options.py` compare the reduced form and the generator options with the original implementation. They need JAX and HyperJAX and are skipped without them.

### Step 3 – Core analyses only (optional)

Extract the two metric archives into `data/metrics/` as `data/README.md` (Section 4) describes, then:

```bash
uv run --isolated --python 3.11.16 --with-requirements requirements-analysis.txt python analysis/reproduce_paper.py
```

This command rewrites the analysis, table and figure files in the checkout; `git status` shows any difference. `--tables` renders the tables and figures from the stored analysis results.

### Step 4 – Train and evaluate with the original implementation (needs HyperJAX)

Follow `data/README.md` for the data; prepared files must match the SHA-256 values in `data/manifests/`.

```bash
python scripts/train.py --run jsrt_bone_he_followup_r1c_r0_fold0_seed1004 --output runs/
python scripts/evaluate.py --run jsrt_bone_he_followup_r1c_r0_fold0_seed1004 \
    --checkpoint runs/<run>/artifacts/checkpoints/<checkpoint> --output evaluation/
```

`--run` takes any `run_id` from `configs/RUNS.csv`. One run takes 2.4–4.4 h on an RTX A6000 (33 h for the original hyperbolic implementation). The evaluator writes `test_metrics.parquet` (PSNR per test unit, corruption, severity and replicate). `docs/reproducibility.md` (Section 3) lists the inputs these two scripts expect.

### Step 5 – Transfer study

Follow `transfer/README.md`: install HypTorch with the patch in `transfer/hyptorch/`, generate the configurations, then train and evaluate. Its analyses, tables and figures are part of Step 1.

---

## 6. Results/Outputs

- `tables/` — the generated tables of the paper:
  - main text: `tab_arms.tex` (Table II), `tab_rules.tex` (Table III), `tab_contrasts.tex` (Table V; the paper adds the row of the replication on bone suppression, from `jsrt_repl_contrasts.csv`), `tab_properties.tex` (Table VI), with their numbers in `main_tables.csv`;
  - supplement: `supp_tab_*.tex` (`docs/reproducibility.md` lists the table number of each file) and the macros `supp_euclid_numbers.tex`;
  - complete arm summary and comparison rows: `glance_summary.csv`, `keycomp_rows.csv`, `euclid_arms.csv`, `euclid_contrasts.csv`;
  - per-seed values and contrast of the paired replication on low-dose CT: `ct_repl_runs.csv`, `ct_repl_contrasts.csv`;
  - per-seed values, arm summaries and contrasts of the replication on bone suppression: `jsrt_repl_runs.csv`, `jsrt_repl_arms.csv`, `jsrt_repl_contrasts.csv`;
  - per-seed values, arm summaries and contrasts of the down-scaling test on low-dose CT: `ct_downscaling_runs.csv`, `ct_downscaling_arms.csv`, `ct_downscaling_contrasts.csv`
- `figures/out/` — the degradation curves (Fig. 3) and the LoDoPaB-CT seeds (Supplementary Fig. S1). Fig. 4 of the paper and Supplementary Fig. S2 show example images of one JSRT test radiograph and one LoDoPaB-CT test slice; they are not included, because no image data are redistributed. Figs. 1 and 2 are schematic drawings
- `analysis/r1_controls/*_inference.csv`, `*_collapse.csv` — contrasts with the readings fixed before the runs (paired crossed bootstrap and seed-level random-effects intervals) and collapse counts
- `analysis/euclidean_baselines/*_inference.csv` — the standard U-Net, the Euclidean generator with one property, and the added seeds of the Euclidean arms
- `analysis/r2_sensitivity/results/` — sensitivity analyses and secondary corruptions
- `analysis/r2_round2/results/` — clean-fit coupling, absolute and adjusted measures, the property factorial, the task × curvature test
- `analysis/r2_bone_metric/results/` — bone-region residual
- `analysis/r2_mechanism/results/` — noise transfer and nonlinearity use
- `transfer/results/`, `transfer/paper/` — the transfer study: analysis tables, Table VII, Fig. 5, Supplementary Tables S31–S40 and Supplementary Fig. S3

---

## 7. Reproducibility Features

- Every run is defined by its resolved configuration; seeds are fixed per run.
- Decision rules were written before each block of runs (`docs/protocol/`); deviations are logged with timestamps.
- Split manifests carry a SHA-256 for every image or slice; the per-run test metrics are listed with their SHA-256 in `data/metrics_SHA256SUMS.txt`.
- The bootstrap uses fixed, named random streams, so the analyses reproduce the shipped tables exactly.
- The source in `src/` is the code the runs executed, with paths made relative to the repository (`docs/reproducibility.md`, Section 1).

### Methodology mapping to the manuscript

| Manuscript | Repository |
|---|---|
| Section III-C, Table I (28-model comparison) | `configs/runs/*m7_generator_confirmatory*`, `results/original_comparison/`, `analysis/seed_robust_inference.py` |
| Section IV and Supplementary Section S-II, Props. 1–3, Cor. S1 | `src/hypergan_exp/models/reduced_form.py`, `tests/test_reduction.py` |
| Sections III-B, V-A and V-B: measure, arms, intervals and decision rules | `configs/RUNS.csv`, `docs/protocol/`, `analysis/r1_controls/analyse_r1_controls.py` (intervals), `analysis/r2_sensitivity/crossed_unpaired.py` |
| Table II (arms and results per arm), Table III (decision rules), Table V (key comparisons), Table VI (the three properties) | `figures/make_main_tables.py` |
| Sections VI-A and VI-C and Supplementary Tables S6, S8, S10 and S12, replication on bone suppression | `analysis/r1_controls/analyse_replication_jsrt.py`, `figures/make_jsrt_replication_tables.py` |
| Section VI-A, curvature (JSRT, CT, DIV2K; knob at 0.5 and 2) | `analysis/r1_controls/analyse_r1c_flat.py`, `analyse_amendment6.py`, `analyse_a7b.py`, `analyse_l0_*.py`, `analyse_r1d_c2.py`, `analyse_a7cdf.py` (R = 0.5), `analyse_a9.py` (R = 2), `analysis/r2_sensitivity/prepare_7a.py`, `analyse_ct_confirm.py` (paired replication on CT) |
| Section VI-B, properties | `analysis/r1_controls/analyse_ablations.py`, `analyse_a7cdf.py`, `analyse_a9.py`, `analysis/r2_round2/` (factorial: `v77_extras.py`) |
| Section VI-C, the down-scaling in a Euclidean generator and the standard U-Net | `src/hypergan_exp/models/euclidean_controls.py`, `analysis/euclidean_baselines/`, `figures/make_euclidean_tables.py`, `analysis/r1_controls/analyse_downscaling_ct.py` (down-scaling test on CT) |
| Section VI-D and Supplementary Section S-VI, controls (augmentation, L1 only, affine normalization, other corruptions, bone region) | `analysis/r1_controls/analyse_r1_controls.py`, `analyse_r1d_c2.py` (C1+aug), `analyse_a7cdf.py`, `analyse_a9.py`, `analysis/r2_sensitivity/`, `analysis/r2_bone_metric/` |
| Section VII-A and Supplementary Section S-VII, noise transfer | `analysis/r2_mechanism/` |
| Fig. 3 | `figures/make_fig_noise_curves.py` |
| Supplementary Fig. S1 | `figures/make_figures_tnnls.py` |
| Supplementary Tables S4–S24 | `figures/make_supplement_*.py`, `figures/make_euclidean_tables.py`, `figures/make_complete_tables.py`, `figures/make_ct_replication_tables.py`, `figures/make_jsrt_replication_tables.py`, `figures/make_ct_downscaling_tables.py` |
| Sections V-C and VI-E, Table IV, Table VII, Fig. 5, Supplementary Section S-VIII (Tables S25–S40, Fig. S3), transfer study | `transfer/` (`transfer/README.md`, Section 3, lists the file of each table) |

`docs/reproducibility.md` lists the supplement's tables with their files and maps the protocol records to the blocks of runs; the records of the transfer study are in `transfer/pilot/`. `docs/protocol/study_history.md` gives the history of the study: how the blocks were added, the deviations from the written plans, and the block-level table of readings and outcomes.

---

## 8. Citation

See `CITATION.cff`. The citation will be completed after publication.

---

## 9. License

MIT License; see `LICENSE`.

---

## 10. Disclaimer

This is research code for reproducing the results of the paper. It is not a medical device and must not be used for clinical decisions.
