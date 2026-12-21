# Core experiments

Use the [CPU replay](../README.md) for all studies. For the core statistical analysis alone,
extract both metric archives as described in the [data guide](../data/README.md) and run

```bash
uv run --isolated --python 3.11.16 --with-requirements requirements-analysis.txt python analysis/reproduce_paper.py
```

This shorter command rewrites the analysis, table and figure files in the checkout. Use `--tables`
to render from existing results. The full replay runs the numerical and tuning checks separately.

## 1. Code used by the runs

- `src/hypergan_exp/` is the code the runs executed, reduced to the modules the trainers (`training.phase1`, `training.lodopab_phase1`), the evaluator (`evaluation.phase1`, `evaluation.fastmri_locked`), the reduced form and the data preparation import.
  - Training modules come from the training code tree.
  - The evaluation-only modules for fastMRI and locked-test materialization (`evaluation/frozen.py`, `evaluation/fastmri_locked.py`, `data/fastmri_knee_locked.py`, `frozen_test_materialization.py` and their imports) come from the evaluation code tree.
  - `evaluation/phase1.py`, which evaluated every follow-up run, is identical in both trees.
- The public paths are relative to the repository or to `HYPERGAN_SHARED_ROOT`. The prediction reader retains the original file digest and value checks.
- **HyperJAX** is the library the runs used; it is not included in this repository.
  - Its source-tree hash over `src`, `pyproject.toml` and `uv.lock` is `332c5f488440f02f8116e7ca964c8c562b8d63a7430e390d9716aebbf26ac7b8`, the value recorded in every configuration (`software.hyperjax_source_hash`).
  - The trainer verifies this hash before training; `scripts/train.py` prepares the copy it checks.
- **Generator options added for the follow-up study** (`model.generator`):
  - `implementation: hyperjax | reduced`;
  - `radial_scale_R` (the curvature knob R);
  - `flat_ablation: none | free_bias | standard_scaling | free_bias_standard_scaling`;
  - and, in `initialization`, the Kaiming option used by A3, A13 and A23;
  - `layer_norm_affine` (Euclidean generator only): a learnable per-channel scale and shift after every layer normalization, initialized to the identity (`models/euclidean_affine.py`);
  - for the R = 2 runs, the bound on `radial_scale_R` is [0, 2] instead of [0, 1];
  - for the Euclidean baselines (Euclidean generator only, `models/euclidean_controls.py`):
    - `residual_output`: the standard U-Net returns clip(input + head, 0, 1), with the head initialized to zero, so it is
      the identity map at initialization;
    - `feature_down_scaling`: the flat network's fixed input scale (0.1) and normalized-feature factor
      min(1, m / (sqrt(c) sqrt(C)));
    - `euclidean_calibration`: every kernel is rescaled so that the mean squared per-pixel norm of a layer's output
      equals that of its input on the calibration batch of H/E.
  - With their defaults, the original configurations resolve exactly as before: `tests/test_generator_options.py`
    loads every shipped configuration and checks that it resolves to itself byte for byte.
- Code comments and the analysis file names refer to the protocol records in `docs/protocol/` by their record
  numbers (Section 5 maps them to the paper).

## 2. Environments

| Use | Python | Key packages |
|---|---|---|
| Training, evaluation | 3.11.16 | JAX/jaxlib 0.5.3 (CUDA 12), optax 0.2.4, numpy 1.26.4, scipy 1.13.1, pandas 2.2.3, pyarrow 17.0.0, pydantic 2.11.7 |
| LoDoPaB-CT runs | 3.11.16 | as above plus h5py 3.11.0 |
| Analyses, figures | 3.11.16 | `requirements-analysis.txt` (CPU) |

Training ran on single NVIDIA RTX A6000 GPUs in float32. The trainers require exactly one visible CUDA device and stop otherwise; model construction, forward passes and gradients can be checked on a CPU with `tests/`. Wall times (from the trainers' logs):
- H/E, original implementation: 33.4–33.5 h;
- C1, reduced form: 4.4 h;
- C0 and the property arms: 2.4–2.5 h;
- E/E: 2.5 h.

## 3. Configurations

`configs/runs/<run_id>.yaml` are the resolved configurations the trainers wrote at the start of each run.

[Data layout](../data/README.md) describes the relative paths under `data/` and `shared/`.
The registry gives the trainer and any required patch, including the three zero-bias runs.
For researchers with the original inputs, `python scripts/train.py --help` and `python scripts/evaluate.py --help`
describe how to run an individual experiment. The scripts use `third_party/hyperjax/` or
`HYPERGAN_HYPERJAX_ROOT` and require the matching replica metadata. The [A6000 environment](../constraints/a6000-cuda12-py311.txt)
and [CT environment](../constraints/a6000-cuda12-ct-py311.txt) list the package versions.
The CT trainer additionally checks the original CUDA overlay audit (`ct_overlay_environment.json`)
against the source tree and CT lock file. Installing `requirements.txt` alone
does not reconstruct those private inputs. The locked fastMRI evaluation has a separate entry point.
For follow-up runs outside the two replications and the CT down-scaling block, supply
`--protocol` to record the specific amendment in place of the default radial-sweep plan.

The `config_hash` stored with a run was computed with the original paths, so it differs from a hash of the edited file. All other fields are unchanged.

## 4. Statistics

- **Robustness measure.** The degradation AUC is the trapezoidal area of the PSNR lost relative to the clean input, over the noise levels σ ∈ {5, 10, 15, 25, 35, 50, 75} (8-bit scale), placed at j/7.
- **Intervals.** Paired crossed bootstrap with 10,000 replicates over test units and seeds. The bootstrap random streams are derived from fixed names, so reruns reproduce the shipped tables bit for bit. The seed-level random-effects interval is reported next to it. Unpaired designs use `analysis/r2_sensitivity/crossed_unpaired.py`.
- **Collapse.** A seed collapses when more than half of the test units fall below the noisy input's PSNR at σ = 75 (LoDoPaB-CT: fixed 5-slice-per-patient sample, replicate 0). Counts have exact Clopper–Pearson bounds.
- **Validity.** A run is valid when its clean PSNR exceeds that of the identity map. Invalid runs are reported and excluded.

### Learning-rate selection of the standard U-Net

The standard U-Net's learning rate was chosen before its main runs, on training data only:
- `data/manifests/jsrt_bone/a10_lr_tuning_fold0_v1.parquet` splits the 191 training radiographs into 153 for training
  and 38 for validation, stratified, with a fixed seed; `analysis/euclidean_baselines/make_tuning_split.py` rebuilds it
  byte for byte from the training manifest.
- One tuning run per candidate (0.3, 1 and 3 times the E/E rate) was scored by its mean clean PSNR on the 38
  validation radiographs; candidates not above the identity map were excluded. The record is
  `results/euclidean_baselines/lr_selection.json`, the tuning runs' validation outputs are next to it, and
  `analysis/euclidean_baselines/select_learning_rate.py` applies the rule to them (0.3 times was selected).

## 5. Protocol records

`docs/protocol/original_comparison/` holds the evaluation plan and the statistical analysis plan of the 28-model comparison.

The [follow-up protocols](protocol/followup/) record what was known at the start of each block.
Some records use generic host names and paths in this copy. The [CT down-scaling plan](protocol/followup/r1c_downscaling_ct.md)
is the fixed file with one item omitted and marked in its text: an item of the list of results seen when the
record was fixed, which concerns results of another study. The evaluations of its runs recorded the SHA-256 of
the complete file, `fd62bc2347ebef8a5654b9b4e4559b40616aa38be7a527379a3436a70dbeb605`.
[Study history](protocol/study_history.md) and Table S6 describe the sequence of the blocks.

| Record | Blocks |
|---|---|
| `r1_jsrt_noise_augmentation_control_v1.md` | noise augmentation: E/E+aug |
| `r1_jsrt_biasfree_control_v1.md` | zero-bias control |
| `r1c_flat_endpoint_radial_sweep_v1.md` | flat network C0 (JSRT, DIV2K), C1 as implementation check; its Section 7 (record 1): augmented retrained generator C1+aug |
| `r1c_amendment2_ingredient_ablation.md` | ablations A1, A2 |
| `r1c_amendment3_lodopab_flat.md` | flat network on CT: C0 vs H/E |
| `r1c_amendment4_lodopab_extra_seeds.md` | more CT seeds |
| `r1c_amendment5_reinstate_a2.md` | A2 reinstated |
| `r1c_amendment6_c1_seeds_and_init.md` | trainer and initialization: C1 seeds, A3, A4 |
| `r1c_amendment7_r2_runs.md` | curvature on CT in the same implementation; more JSRT seeds; no adversarial term; one property kept (A12, A13, A23); half knob C0.5 |
| `r1c_amendment9_revision_controls.md` | higher curvature (R = 2); affine normalization; property rule (more A12, A23 seeds) |
| `r1c_amendment10_euclidean_baselines.md` | standard U-Net with learning-rate selection; E/E + down-scaling; E/E + calibrated initialization; more E/E, E/E+aug and CT E/E seeds |
| `r1c_confirmatory_ct.md` | paired replication on CT: C0 and C1 on five new seeds, the same in both arms |
| `r1c_replication_jsrt.md` | replication on JSRT: C0, C1, E/E and E/E + down-scaling on five new seeds, the same in all four arms |
| `r1c_downscaling_ct.md` | down-scaling test on CT: E/E and E/E + down-scaling on the five seeds of the paired replication on CT, whose C0 and C1 runs serve as references |
| `r1c_deviations.md` | deviations from the written plans (`protocol/study_history.md`, Section 2) |
| `r1c_downscaling_ct_deviations.md` | deviation of the down-scaling test on CT (`protocol/study_history.md`, Section 2) |

No record numbered 8 was issued.

The follow-up is exploratory. Each block's readings were fixed before its runs, but blocks were added after interim results on the same test sets; the records state what had been seen when each was written.

The two replications, on LoDoPaB-CT and on JSRT, and the down-scaling test on LoDoPaB-CT are the only blocks whose
seeds, pairing, readings and analysis scripts were all fixed before their runs. Each is analysed on its own and reuses
the test set of its task; the down-scaling test takes the C0 and C1 runs of the LoDoPaB-CT replication as its reference
arms. Each record gives the SHA-256 of the analysis script as frozen before the runs:
- `analysis/r1_controls/analyse_ct_confirm.py` differs from its frozen file only in where it reads the per-run metrics
  and the slice sample, and in one paragraph of its docstring;
- `analysis/r1_controls/analyse_replication_jsrt.py` differs from its frozen file only in where it reads the per-run
  metrics and the stored contrast of its self-test, and in the docstring lines that name these places;
- `analysis/r1_controls/analyse_downscaling_ct.py` differs from its frozen file only in where it reads the per-run
  metrics and the stored results of its self-test, and in the docstring lines that name these places.

The records of the two replications say that the block was planned for a revision of the paper and would not be added
to the submitted manuscript. Both blocks finished before submission, and the submitted paper reports them, whatever
they showed: the LoDoPaB-CT replication in Section VI-A, the JSRT replication in Sections VI-A and VI-C, and both in
the supplement. The record of the down-scaling test fixes that its result replaces the paper's statement that the
down-scaling was untested on low-dose CT, whatever it shows; the paper reports it in Section VI-C and in the supplement.

The records and the analysis scripts name the verdicts as they were written down; the paper uses one name for each: *retained* for *not necessary* and *suffices*, *lost* for *necessary* and *does not suffice*, *equivalent* for *passes* and *matched*, and *undecided* for *inconclusive*.

`protocol/study_history.md` holds the account of the study that the supplement gives only in brief: how the blocks
were added, the deviations with their timing and reasons, the acceptance of the reduced-form trainer, the zero-bias
control, stalled starts, and the Euclidean generators added after the main results.

## 6. Generated tables and figures

| Paper | File in `tables/` or `figures/out/` | Generator in `figures/` |
|---|---|---|
| Tables II, III, V, VI | `tab_arms.tex`, `tab_rules.tex`, `tab_contrasts.tex`, `tab_properties.tex` | `make_main_tables.py` |
| Fig. 3 | `fig_noise_curves.pdf` | `make_fig_noise_curves.py` |
| Supplementary Fig. S1 | `fig_lodopab_seeds.pdf` | `make_figures_tnnls.py` |
| Table S4 | `supp_tab_lr_selection.tex` | `make_supplement_assembled.py` |
| Table S6, the four rows of the sets added after all main results were known | `supp_tab_sets_euclid.tex` | `make_supplement_assembled.py` |
| Table S7 | `supp_tab_levels.tex`, `supp_tab_r2_levels.tex`, `supp_tab_r2_clip.tex` | `make_supplement_tables.py`, `make_supplement_round2.py` |
| Table S8 | `supp_tab_arms.tex` | `make_supplement_assembled.py` |
| Tables S9, S10, S11 | `supp_tab_seeds_jsrt.tex`, `supp_tab_seeds_jsrt_a7.tex`, `supp_tab_seeds_lodopab.tex` | `make_supplement_tables.py`; the replication rows of Table S10: `make_jsrt_replication_tables.py`, of Table S11: `make_ct_replication_tables.py`; the rows of the down-scaling test in Table S11: `make_ct_downscaling_tables.py` |
| Table S12 | `supp_tab_comparisons_all.tex` | `make_supplement_assembled.py` (from `supp_tab_comparisons.tex`, `supp_tab_sens_delta.tex`, `ct_repl_contrasts.csv`, `jsrt_repl_contrasts.csv` and `ct_downscaling_contrasts.csv`) |
| Table S13 | `supp_tab_r2_factorial.tex` | `make_supplement_round2.py` |
| Tables S14, S15, S16 | `supp_tab_euclid_seeds.tex`, `supp_tab_euclid_more.tex`, `supp_tab_euclid_comp.tex` | `make_euclidean_tables.py`, cut out by `make_supplement_assembled.py` |
| Tables S17, S18, S19, S20 | `supp_tab_sens_delta.tex`, `supp_tab_sens_collapse.tex`, `supp_tab_sens_secondary.tex`, `supp_tab_sens_bone.tex` | `make_supplement_sensitivity.py` |
| Table S21 | `supp_tab_r2_key.tex` | `make_supplement_round2.py` |
| Table S22 | `supp_tab_mech_transfer.tex`, `supp_tab_r2_holm.tex` | `make_supplement_mechanism.py`, `make_supplement_round2.py` |
| Table S23 | `supp_tab_mech.tex` | `make_supplement_mechanism.py` |
| Table S24 | `supp_tab_stuck.tex` | `make_supplement_tables.py` |

- Tables S1–S3 and S5 are written by hand in the supplement (data, arm definitions, training settings, numerical checks).
- Table V of the paper is `tab_contrasts.tex` with one added row, the comparison of C0 with C1 in the replication on JSRT (`jsrt_repl_contrasts.csv`; also in Table S12). Table IV (training and test conditions of the transfer study) is written by hand.
- Table VII, Fig. 5, Tables S25–S40 and Fig. S3 belong to the transfer study: [transfer guide](../transfer/README.md).
- `supp_tab_sens_numbers.tex` and `supp_euclid_numbers.tex` define the numbers that the supplement's text quotes.
- `supp_s_euclid.tex`, `supp_tab_blocks_euclid.tex` and `supp_tab_comparisons.tex` are intermediate files that `make_supplement_assembled.py` reads.
- `make_complete_tables.py` writes the complete arm summary and comparison rows (`glance_summary.csv`, `keycomp_rows.csv`) from which the main-text and supplement tables select.
- `make_ct_replication_tables.py` writes the per-seed values and the contrast of the paired replication on LoDoPaB-CT (`ct_repl_runs.csv`, `ct_repl_contrasts.csv`).
- `make_jsrt_replication_tables.py` writes the per-seed values, the arm summaries and the contrasts of the replication on JSRT (`jsrt_repl_runs.csv`, `jsrt_repl_arms.csv`, `jsrt_repl_contrasts.csv`).
- `make_ct_downscaling_tables.py` writes the per-seed values, the arm summaries and the contrasts of the down-scaling test on LoDoPaB-CT (`ct_downscaling_runs.csv`, `ct_downscaling_arms.csv`, `ct_downscaling_contrasts.csv`).
- The figure PDFs are written without a creation date, so reruns reproduce them. The paper's file of Fig. 3 was rendered from the same script with a newer Matplotlib and shows the same curves.

### Numerical checks

For S5, [summarize.py](../analysis/reduction/summarize.py) reads numeric comparisons from
`verification_inputs.tar.gz`. The [summary](../results/reduction.csv) separates the maximum global
parameter-gradient error (1.06 × 10⁻¹⁴) from the largest single-array error (9.83 × 10⁻¹⁴)
and input-gradient error (3.17 × 10⁻¹⁴). [mp_validation.py](../analysis/reduction/mp_validation.py)
evaluates the scalar identities independently at 60 and 120 digits. The 60-digit bound
of 3 × 10⁻⁵⁹ applies to the scores. The tangent output has relative errors up to 6.10 × 10⁻³⁰
at 60 digits and 6.38 × 10⁻⁹⁰ at 120 digits.

For S22 the replay preserves the paper's rounding. Holm adjustment uses four-decimal intermediate
values. With unrounded inputs the adjusted CT gain value at σ = 35 rounds to 0.63 (paper 0.64)
and the CT mid-band ratio at σ = 75 rounds to 1.390 (paper 1.389). Neither decision changes.

## 7. Analyses that need checkpoints or predictions

`analysis/reproduce_paper.py` needs only the per-run metrics. The following analyses also need trained checkpoints, stored predictions or raw data. Their outputs ship in the repository, and their scripts are included for completeness:

| Analysis | Script | Needs |
|---|---|---|
| Per-image failure-mode table of the original comparison | `analysis/failure_modes_extract.py` | evaluation outputs of the 28 runs |
| Secondary-corruption inputs | `analysis/r2_sensitivity/server_secondary_inputs.py` | evaluation outputs |
| Bone-region residual | `analysis/r2_bone_metric/server_bone_metric.py` | stored JSRT predictions and data |
| Noise transfer, nonlinearity use, task statistics | `analysis/r2_mechanism/scripts/` | checkpoints, data |
| Bias magnitude | `analysis/bias_magnitude/scripts/` | checkpoints |
| Stalled starts | `analysis/stalled_starts/scan_saturated_starts_v2.py` | the runs' `training_log.jsonl` |

The replay uses the [archived inputs](../data/analysis_inputs.txt) for these analyses.
For extraction from the original measurements, `HYPERGAN_SHARED_ROOT` defaults to `shared/`.
Under it, evaluation and training outputs follow
`{evaluation,training}/{original_comparison,followup}/<run_id>/artifacts/`.
`HGC_DATA` points to the raw data root, defaulting to `data/raw/`. The metadata for a run
must resolve to the user's own checkpoints and stored predictions. For the bias analysis, store each original
training-only diagnostic batch in `checkpoint_diagnostics/<run_id>/artifacts/diagnostic_batch.json`
under the same shared root.

### Image examples

Figures 4 and S2 require the original images and predictions. Use the first `source_unit_id`
in lexicographic order in each locked test manifest. Use replicate 0 of the Gaussian axis
at severity orders 0, 5 and 7 (clean, σ = 35 and σ = 75). For JSRT use seed 1002 with
E/E, H/E, C0 and C1. For CT use seed 1004 with E/E, C0 and C1. Compute PSNR against the
target with data range 1 at full resolution, then average non-overlapping 4 × 4 blocks
for the JSRT display. Keep the CT slice at 362 × 362.
