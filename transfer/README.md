# Transfer study

Use the [full CPU replay](../README.md) for the analyses, tables and figures. The primary
analysis uses 191 valid runs. The post hoc sensitivity analysis uses all 200 completed runs.
Both apply the same frozen [analysis script](pilot/analyse_pilot.py). The result directories
hold checksums including the large `T8_diagnostics.csv` files, which the replay recreates.

## 1. Experiments and timing

- The JSRT implementation check used four arms and five seeds each. It met all four specified
  criteria. [Table S30 inputs](results/implementation_check/) and [protocol](code/validation/GATE_reproduction.md)
  describe the comparison with JAX. The JSRT source snapshot (`6532a85e6d09`) in
  `verification_inputs.tar.gz` predates the transfer trainer (`a069a9a26f6e`).
- The [validation ledger](results/lr_selection.csv) records 120 initial trials and 26 extension
  trials, all with seed 4000. The [selected rates](results/fixed_analysis/T9_lr_selection.csv)
  apply to both arms in each family. Five seeds (4001–4005) per arm and dataset give 200 runs.
- The [timing benchmark](results/timing_benchmark.csv) supplies the inference cost estimates.
  The primary [results](results/fixed_analysis/) and [sensitivity results](results/all_seeds_sensitivity/)
  include validity, outcomes, contrasts, external tests, training costs and diagnostic summaries.

### Implementation precision

[Recorded comparisons](results/precision_checks.csv) give the relative differences behind the
implementation paragraph preceding Table S30. The float64 rows cover raw forward outputs,
per-array gradient maxima and changes in parameters. The four float32 rows are the two
logged-loss exceptions on each RTX model. In each case two of eight tests exceeded the
predefined limit. Recomputing these errors from scratch requires the original checkpoints
and image batches. The 20-run JSRT check is separate.

| Arm tag | Arm in the paper |
|---|---|
| `nafnet`, `nafnetscal` | NAFNet, NAFNet+scal. |
| `nafnetaug`, `nafnetscalaug` | NAFNet+aug, NAFNet+scal.+aug |
| `lnunet`, `lnunetscal` | E/E, E/E+scal. |
| `innorm`, `innormscal` | E/E (IN), E/E (IN)+scal. |
| `r0`, `r1reduced` | C0, C1 |

## 2. Data

No image data are redistributed. Each dataset must be obtained from its source under its own terms.

| Dataset (name in the code) | Source and version | Terms, as stated by the source |
|---|---|---|
| Mayo abdomen CT, Mayo chest CT (`mayo_ldct_abdomen`, `mayo_ldct_chest`) | TCIA collection *LDCT-and-Projection-data*, version 8, doi 10.7937/9npb-2637 | CC BY 4.0 |
| M4Raw (`m4raw_denoise`) | Zenodo record 8056074, version 1.6 | CC BY 4.0 |
| ct2xr (`ct2xr_bone`) | Hugging Face dataset `qureaiorg/ct2xr-projections`, revision `547d9f9e` | CC BY-NC-SA 4.0 |
| JSRT, external test set (`jsrt_bone_anchor`) | as in the [core datasets](../data/README.md) | JSRT database terms |
| SZCH-X-Rays, external test set (`szch_des`) | Hugging Face dataset `diaoquesang/SZCH-X-Rays`, revision `f48b9a25` | CC BY-NC 4.0 |
| LoDoPaB-CT, external test set (`lodopab_ct_external`) | Zenodo record 3384092, test part | CC BY 4.0 |
| fastMRI knee, external test set (`fastmri_knee_external`) | fastMRI single-coil validation archive, after registration | fastMRI data sharing agreement |

Splits, image counts and test levels are in Supplementary Tables S25 and S26. [Preparation](code/data/README.md) describes the
prepared format, the degradation levels and the preparation scripts. The [file lists](code/data/sources/)
record the selected Mayo series and ct2xr files.

## 3. Paper exports

| Paper | File in `paper/` |
|---|---|
| Table VII | `tables/M_transfer_results.tex` |
| Fig. 5 | `fig_transfer_contrasts_v2.pdf` |
| Supplementary Table S31 | `tables/S_invalid.tex` |
| Supplementary Table S32 | `tables/S_arms.tex` |
| Supplementary Table S33 | `tables/S_results.tex` |
| Supplementary Table S34 | `tables/S_outcomes.tex` |
| Supplementary Table S35 | `tables/S_secondary.tex` |
| Supplementary Table S36 | `tables/S_descriptive.tex` |
| Supplementary Table S37 | `tables/S_external.tex` |
| Supplementary Table S38 | `tables/S_revival.tex` |
| Supplementary Table S39 | `tables/S_compute.tex` |
| Supplementary Table S40 | `tables/S_sensitivity.tex` |
| Supplementary Fig. S3 | `fig_supp_transfer_levels_v2.pdf` |

`numbers.json` and `numbers_sensitivity.json` hold every number and verdict that the text quotes. Supplementary
Tables S25 to S27 and S29 are written by hand; Table S28 comes from `pilot/check_innorm_absorption.py` (record
in `pilot/check_innorm_absorption.json`), and Table S30 from `results/implementation_check/`.

## 4. Optional training and tests

The frozen replay above needs none of these steps. To inspect or retrain the PyTorch models
on Linux with CUDA 12.1, follow the [HypTorch instructions](hyptorch/README.md) and run from
the repository root. The environment command targets a dedicated virtual environment.

```bash
uv venv --python 3.11.11 transfer/.venv
source transfer/.venv/bin/activate
uv pip sync --require-hashes --index-strategy unsafe-best-match transfer/code/env/requirements.lock
export PYTHONPATH="$PWD/transfer/code:$PWD/third_party/HypTorch/src"
export WCH_ENV_LOCK="$PWD/transfer/code/env/requirements.lock"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m validation.make_gate_configs
python -m validation.make_pilot_configs
python -m pytest -q transfer/code/tests_torch transfer/code/data/tests
```

The two generators write 20 JSRT, 146 tuning and 200 transfer configurations under
`transfer/code/configs/`. All data paths are relative to the repository root.
Optional tests need additional [data dependencies](code/data/README.md) or an NAFNet checkout
at `NAFNET_ROOT`. The pinned NAFNet fixture is included.

With the [datasets prepared](code/data/README.md), a single transfer run uses

```bash
config=transfer/code/configs/pilot/runs/mayo_ldct_abdomen__nafnet__seed4001.yaml
run=runs/mayo_ldct_abdomen/nafnet/seed4001
python -m train.run --config "$config" --output "$run"
python -m train.pilot_evaluate --config "$config" --run "$run"
```

The evaluator writes per-test-set metrics and diagnostics. [Task measures](code/data/README.md)
require the restored images, the study-specific reference masks and external segmentation tools.
