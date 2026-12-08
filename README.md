# Does Curvature Make a Hyperbolic GAN Generator Robust to Noise?

This repository (HypFlatGAN) contains the source code, run configurations, protocol records, derived results and analysis scripts associated with the manuscript:

Lukáš Jochymek, Markéta Vašinková and Petr Gajdoš (VSB – Technical University of Ostrava)
**Does Curvature Make a Hyperbolic GAN Generator Robust to Noise?**
(2026)

---

## 1. Overview

A Poincaré-ball U-Net generator (HNN++ layers) in a conditional GAN withstood unseen Gaussian noise on chest-radiograph bone suppression (JSRT) and low-dose CT (LoDoPaB-CT), where an architecturally matched Euclidean generator mostly collapsed. The study asks whether curvature causes this robustness.

The generator is rewritten exactly as a network of ordinary convolutions with a curvature knob R (curvature c = 0.1R², feature radius m = R). R = 1 is the hyperbolic generator (arm C1); R = 0 is a flat network with the Euclidean function class that keeps the hyperbolic parameterization and initialization (arm C0). Further arms:
- remove the three layer properties (bias tie, feature down-scaling, calibrated initialization), alone and in every combination;
- add noise augmentation, drop the adversarial loss, or set the knob to R = 0.5 or R = 2;
- change the Euclidean generator: affine layer normalization, a standard U-Net with a residual output and a tuned learning rate, and the Euclidean generator with only the feature down-scaling or only the calibrated initialization;
- repeat the low-dose CT comparison of C0 with C1 as a paired replication on five new seeds, with its seeds, rule and analysis script fixed before its runs;
- repeat C0, C1, E/E and E/E with the feature down-scaling on bone suppression as a replication on five new seeds, the same in all four arms, with its seeds, rules and analysis script fixed before its runs.

The repository reproduces:
- the 178 training runs from their configurations (training needs HyperJAX, see Section 3): 28 of the original comparison, 87 of the follow-up study, 33 of the Euclidean generators added later (3 of them learning-rate tuning runs), 10 of the paired replication on low-dose CT and 20 of the replication on bone suppression. Of these, 175 were evaluated on the test set, 17 are invalid by the validity rule, and 158 enter the analyses;
- the locked-test evaluation under Gaussian, Poisson, speckle, brightness and contrast corruptions;
- every statistical result and table of the paper, and its result figures, from the per-run test metrics;
- numerical checks of Propositions 1–3 and Corollary 1.

---

## 2. Datasets

Four public datasets are used; none is redistributed here.

- **JSRT** chest radiographs with the bone-suppressed (BSE-JSRT) release: bone suppression, 191 training and 50 test radiographs (fold 0).
- **LoDoPaB-CT**: low-dose CT reconstruction, 692 training and 60 test patients.
- **fastMRI** (knee, single-coil): undersampled MRI reconstruction (original comparison only).
- **DIV2K**: natural-image restoration control (trained with noise).

`data/README.md` gives the sources, terms of use and preparation steps. The exact training and test splits, with a SHA-256 for every file, are in `data/manifests/`.

---

## 3. System Requirements

- Linux, Python 3.11.
- Training and evaluation: one NVIDIA GPU (the paper used RTX A6000, 48 GB), CUDA 12, packages in `requirements.txt` (JAX 0.5.3). The trainers stop without a CUDA device. CT data preparation additionally needs `astra-toolbox`.
- Analyses, tables, figures and tests: CPU only. The analyses need `requirements-analysis.txt`; the tests need JAX (`requirements.txt`, which also runs on a CPU).
- HyperJAX, the authors' hyperbolic layer library used by the runs (base commit `e6bf3aa`), is not included in this repository. Training, evaluation, `tests/test_reduction.py` and `tests/test_generator_options.py` need it (the two tests are skipped without it); the analyses, tables and figures do not.

```bash
git clone https://github.com/lowoncuties/HypFlatGAN.git && cd HypFlatGAN
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analysis.txt          # analyses only
pip install -r requirements.txt                   # training, evaluation and tests
export PYTHONPATH=$PWD/src
```

---

## 4. Repository Structure

- `src/hypergan_exp/` — generator and discriminator construction, the reduced form with the curvature knob (`models/reduced_form.py`), the Euclidean generator options (`models/euclidean_affine.py`, `models/euclidean_controls.py`), trainers, locked-test evaluator, corruptions, data loaders and preparation
- `configs/runs/` — the resolved configuration of each of the 178 runs; `configs/RUNS.csv` maps run → arm → dataset → seed → trainer
- `scripts/` — `train.py` and `evaluate.py`
- `data/` — preparation guide, split manifests, checksums of the per-run test metrics
- `analysis/` — statistical analyses (one folder per group of analyses) and their result tables; `analysis/reproduce_paper.py` runs them all
- `results/original_comparison/` — unit-level metrics and effects of the 28-model comparison
- `results/euclidean_baselines/` — learning-rate selection record of the standard U-Net and the validation outputs behind it
- `figures/`, `tables/` — generators and outputs of the paper's result figures and of its generated tables (main text and supplement)
- `tests/` — numerical checks of the reduction, of the generator options and of the run configurations
- `docs/` — reproducibility notes (`reproducibility.md`), the protocol records of every block of runs and the history of the study (`protocol/`)

---

## 5. Reproducing the Experiments

### Step 1 – Check the reduction and the generator options

```bash
JAX_PLATFORMS=cpu python -m pytest tests
```

- `tests/test_reduction.py` compares the reduced form with the HyperJAX generator (twice: with the training code and with an independent NumPy transcription), and checks the curvature rescaling, the O(R²) flat limit and the radius bound (skipped without HyperJAX).
- `tests/test_generator_options.py` checks the options added in the follow-up study: the affine normalization, the knob range, the three Euclidean-generator options, and that every shipped configuration resolves to itself with this code (skipped without HyperJAX).

Together they take about three minutes on a CPU.

### Step 2 – Prepare the data

Follow `data/README.md`. Prepared files must match the SHA-256 values in `data/manifests/`.

### Step 3 – Train

```bash
python scripts/train.py --run jsrt_bone_he_followup_r1c_r0_fold0_seed1004 --output runs/
```

`--run` takes any `run_id` from `configs/RUNS.csv`; the three zero-bias controls train on a patched copy of the code (`scripts/patches/zero_bias_control.diff`), applied automatically. One run takes 2.4–4.4 h on an RTX A6000 (33 h for the original HNN++ implementation, arm H/E).

### Step 4 – Evaluate on the locked test set

```bash
python scripts/evaluate.py --run jsrt_bone_he_followup_r1c_r0_fold0_seed1004 \
    --checkpoint runs/<run>/artifacts/checkpoints/<checkpoint> --output evaluation/
```

The evaluator writes `test_metrics.parquet` (PSNR per test unit, corruption, severity and replicate).

### Step 5 – Reproduce the analyses, tables and figures

Place the 150 per-run `*_test_metrics.parquet` files in `data/metrics/` (from your own Step 4, or from the archived metrics, see `data/README.md`), then:

```bash
python analysis/reproduce_paper.py          # all analyses, then tables and figures
python analysis/reproduce_paper.py --tables # tables and figures only
```

The regenerated files replace the shipped ones; `git status` shows any difference. The tables reproduce byte for byte.

### Step 6 – Learning-rate selection of the standard U-Net (optional)

```bash
python analysis/euclidean_baselines/make_tuning_split.py /tmp/split.parquet   # rebuilds the 153/38 split
python analysis/euclidean_baselines/select_learning_rate.py                   # applies the selection rule
```

---

## 6. Results/Outputs

- `tables/` — the generated tables of the paper:
  - main text: `tab_arms.tex` (Table II), `tab_rules.tex` (Table III), `tab_contrasts.tex` (Table IV), `tab_properties.tex` (Table V), with their numbers in `main_tables.csv`;
  - supplement: `supp_tab_*.tex` (`docs/reproducibility.md` lists the table number of each file) and the macros `supp_euclid_numbers.tex`;
  - complete arm summary and comparison rows: `glance_summary.csv`, `keycomp_rows.csv`, `euclid_arms.csv`, `euclid_contrasts.csv`;
  - per-seed values and contrast of the paired replication on low-dose CT: `ct_repl_runs.csv`, `ct_repl_contrasts.csv`;
  - per-seed values, arm summaries and contrasts of the replication on bone suppression: `jsrt_repl_runs.csv`, `jsrt_repl_arms.csv`, `jsrt_repl_contrasts.csv`
- `figures/out/` — the degradation curves (Fig. 2) and the LoDoPaB-CT seeds (Supplementary Fig. S1). Fig. 3 of the paper and Supplementary Fig. S2 show example images of one JSRT test radiograph and one LoDoPaB-CT test slice; they are not included, because no image data are redistributed
- `analysis/r1_controls/*_inference.csv`, `*_collapse.csv` — contrasts with the readings fixed before the runs (paired crossed bootstrap and seed-level random-effects intervals) and collapse counts
- `analysis/euclidean_baselines/*_inference.csv` — the standard U-Net, the Euclidean generator with one property, and the added seeds of the Euclidean arms
- `analysis/r2_sensitivity/results/` — sensitivity analyses and secondary corruptions
- `analysis/r2_round2/results/` — clean-fit coupling, absolute and adjusted measures, the property factorial, the task × curvature test
- `analysis/r2_bone_metric/results/` — bone-region residual
- `analysis/r2_mechanism/results/` — noise transfer and nonlinearity use

---

## 7. Reproducibility Features

- Every run is defined by its resolved configuration; seeds are fixed per run.
- Decision rules were written before each block of runs (`docs/protocol/`); deviations are logged with timestamps.
- Split manifests carry a SHA-256 for every image or slice; the per-run test metrics are listed with their SHA-256 in `data/metrics_SHA256SUMS.txt`.
- The bootstrap uses fixed, named random streams, so the analyses reproduce the shipped tables exactly.
- The source in `src/` is the code the runs executed; only storage paths were changed (`docs/reproducibility.md`).

### Methodology mapping to the manuscript

| Manuscript | Repository |
|---|---|
| Section III, Table I (28-model comparison) | `configs/runs/*m7_generator_confirmatory*`, `results/original_comparison/`, `analysis/seed_robust_inference.py` |
| Section IV, Props. 1–3, Cor. 1 | `src/hypergan_exp/models/reduced_form.py`, `tests/test_reduction.py` |
| Section V, arms, measure, intervals and decision rules | `configs/RUNS.csv`, `docs/protocol/`, `analysis/r1_controls/analyse_r1_controls.py` (intervals), `analysis/r2_sensitivity/crossed_unpaired.py` |
| Table II (arms and results per arm), Table III (decision rules), Table IV (key comparisons), Table V (the three properties) | `figures/make_main_tables.py` |
| Section V-B (design of the follow-up) and Supplementary Tables S6, S8, S10 and S12, replication on bone suppression | `analysis/r1_controls/analyse_replication_jsrt.py`, `figures/make_jsrt_replication_tables.py` |
| Section VI-A, curvature (JSRT, CT, DIV2K; knob at 0.5 and 2) | `analysis/r1_controls/analyse_r1c_flat.py`, `analyse_amendment6.py`, `analyse_a7b.py`, `analyse_l0_*.py`, `analyse_r1d_c2.py`, `analyse_a7cdf.py` (R = 0.5), `analyse_a9.py` (R = 2), `analysis/r2_sensitivity/prepare_7a.py`, `analyse_ct_confirm.py` (paired replication on CT) |
| Section VI-B, properties | `analysis/r1_controls/analyse_ablations.py`, `analyse_a7cdf.py`, `analyse_a9.py`, `analysis/r2_round2/` (factorial: `v77_extras.py`) |
| Section VI-C, the down-scaling in a Euclidean generator and the standard U-Net | `src/hypergan_exp/models/euclidean_controls.py`, `analysis/euclidean_baselines/`, `figures/make_euclidean_tables.py` |
| Section VI-D, controls (augmentation, L1 only, affine normalization, other corruptions, bone region) | `analysis/r1_controls/analyse_r1_controls.py`, `analyse_r1d_c2.py` (C1+aug), `analyse_a7cdf.py`, `analyse_a9.py`, `analysis/r2_sensitivity/`, `analysis/r2_bone_metric/` |
| Section VII-A, noise transfer | `analysis/r2_mechanism/` |
| Fig. 2 | `figures/make_fig_noise_curves.py` |
| Supplementary Fig. S1 | `figures/make_figures_tnnls.py` |
| Supplementary tables | `figures/make_supplement_*.py`, `figures/make_euclidean_tables.py`, `figures/make_complete_tables.py`, `figures/make_ct_replication_tables.py`, `figures/make_jsrt_replication_tables.py` |

`docs/reproducibility.md` lists the supplement's tables with their files and maps the protocol records to the blocks of runs. `docs/protocol/study_history.md` gives the history of the study: how the blocks were added, the deviations from the written plans, and the block-level table of readings and outcomes.

---

## 8. Citation

See `CITATION.cff`. The citation will be completed after publication.

---

## 9. License

MIT License; see `LICENSE`.

---

## 10. Disclaimer

This is research code for reproducing the results of the paper. It is not a medical device and must not be used for clinical decisions.
