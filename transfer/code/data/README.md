# Transfer data and task measures

Use the [transfer environment](../../README.md) from the repository root. The full CPU replay
reads the resulting tables directly. This guide covers preparing images and measuring a fresh run.

| File | What it does |
|---|---|
| `degradations.py` | Test-time degradation models: CT dose reduction (projection-domain Poisson model; residual scaling for image pairs), MRI k-space noise, radiograph quantum noise. float64 reference, `dtype=np.float32` for use |
| `prep_common.py` | Fixed 8-bit views, PNG writing with SHA-256, splits by patient with disjoint test sets, manifest writer |
| `prepare_m4raw.py`, `prepare_ct2xr.py`, `prepare_mayo.py`, `prepare_jsrt_anchor.py` | Raw data → image pairs, manifests, degraded test sets |
| `prepare_szch.py`, `prepare_lodopab_external.py`, `prepare_fastmri_external.py` | The three external test sets (no network is trained on them) |
| `external.py`, `fbp.py` | Functions of the external sets: HU conversion of LoDoPaB-CT, fastMRI reference image and noise level, M4Raw noise of one repetition, pairs of SZCH; filtered back-projection in NumPy (independent check of the first study's operator) |
| `properties.py`, `make_predictions.py` | Image properties measured before training; the table the predictions are read from |
| `task_measures.py`, `task_feasibility.py`, `task_feasibility_summary.py` | Task-relevant measures (Dice, bone score, 8-bit view back to HU, NIfTI geometry) and their feasibility check on reference and input images |
| `task_stage.py`, `check_task_stage.py` | The stage that writes `task__<test_set>.csv` for a finished run, its checks on real data (section "Task-measure stage") |
| `check_external_loading.py`, `check_fastmri_noise_reference.py` | Checks run once on the server after the external sets were prepared |
| `torch_datasets.py` | `PairedImageDataset`, `training_dataset`, `degraded_test_dataset`; reads the 16-bit JSRT references by (v + 128) div 257 |
| `layout.py` | Dataset names and relative paths, external sets included |
| `sources/` | Lists of the selected ct2xr files and Mayo series |
| `tests/` | Two independent checks per function; wrapper tests; the preparers on synthetic sources |

## Preparation

Install the optional preparation dependencies with `uv pip install h5py pydicom`.
The preparation modules take explicit input and output locations. Use the paths under
`data/prepared/` expected by [the configuration generator](../validation/make_pilot_configs.py).
To inspect a preparer and run the synthetic data tests, use

```bash
python -m data.prepare_mayo --help
python -m data.prepare_lodopab_external --help
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q transfer/code/data/tests
```

Tests skip optional components when unavailable. The CT operator checks require ODL 0.8.1,
ASTRA 2.5.0 and NumPy 1.26.4 in a separate environment.

## Prepared data format

`data/prepared/<dataset>/data/` holds 8-bit one-channel PNG files; `data/prepared/<dataset>/manifests/` holds
`<dataset>_split{A,B}_train.parquet` (partitions `train` and `validation`) and
`<dataset>_split{A,B}_test.parquet` (partition `test`).

Columns: `dataset`, `sample_id`, `source_unit_id` (unique per row), `patient_id` (the independent unit),
`source_relpath`, `target_relpath`, `source_sha256`, `target_sha256`, `width`, `height`, `channels`,
`partition`, and for the level of a row `degradation`, `level`, `level_value`, `replicate`.

A test manifest has one row per test image, degradation level and realization. The degraded inputs are files,
so every model and every framework sees identical test inputs.

External test sets have one manifest each, `data/prepared/<set>/manifests/<set>_test.parquet` (partition `test`):
`jsrt_bone_anchor`, `szch_des`, `lodopab_ct_external`, `fastmri_knee_external`
(`layout.external_test_manifest`, `layout.external_image_root`). The reference images of `jsrt_bone_anchor` are
the first study's 16-bit files; the wrapper maps them to 8 bits. Keep fastMRI derivatives private.

## Degradation levels in the test sets

| Dataset | Trained level | Harder levels | Easier levels |
|---|---|---|---|
| `mayo_ldct_abdomen` (25% dose), `mayo_ldct_chest` (10% dose) | residual scale α = 1 | α = 1.5, 2, 3 | α = 0.5, 0 |
| `m4raw_denoise` | one repetition | k-space noise × 1.25, 1.5, 2, 3 | mean of two repetitions (contrasts with three repetitions) |
| `ct2xr_bone`, JSRT anchor, `szch_des` | dose as provided | 30%, 10%, 3%, 1%, 0.3% dose | – |
| `lodopab_ct_external` | residual scale α = 1 (the provided observation) | α = 1.5, 2, 3 | α = 0.5, 0 |
| `fastmri_knee_external` | k-space noise × 1 (the noise of one M4Raw repetition relative to the intensity scale) | × 1.25, 1.5, 2, 3 | – |

Detector constants of the radiograph model (10⁵ photons, largest line integral 4), the HU windows (abdomen −160
to 240, chest −1350 to 150) and the provided dose fractions of the Mayo data are fixed in
`pilot/protocol_pilot_v1.md`.

## Task-measure stage

`task__<test_set>.csv` (columns `patient_id`, `level`, `value`) holds the task-relevant measure of every test unit
at the trained level and at each harder level; the analysis script reads it from the run folder.

| Test set | Restored | Tool | Value of a unit at a level |
|---|---|---|---|
| `mayo_ldct_abdomen`, `mayo_ldct_chest` | every slice of the 8 test patients at α = 1, 1.5, 2, 3 (first realization), inputs by the functions that made the manifest files | TotalSegmentator 2.18.0, task `total`, on the 8-bit output mapped back to HU inside the window | mean over the listed structures of the Dice against the masks of the full-dose volume in the same 8-bit view |
| `m4raw_denoise` | every slice of the 75 test volumes at ×1, ×1.25, ×1.5, ×2, ×3 (files of the test manifest, first realization) | SynthSeg 1.0 | mean over the contrasts of the subject and the six structures of the Dice against the masks of the reference volume |
| `ct2xr_bone` | every test image at every level and realization | none | mean over the realizations of the bone score, with the dataset's own bone component |

The structure lists are read from the `task:` rows of the evaluation registry; a test set whose row is not
`available` gets no table. Reference masks are made once per test set (cache) and reused for every run.

Inspect each stage's arguments with

```bash
python -m data.task_stage cache --help
python -m data.task_stage reference-masks --help
python -m data.task_stage restore --help
python -m data.task_stage volumes --help
python -m data.task_stage segment --help
python -m data.task_stage score --help
```

Use a common cache for the references and a separate working directory per run. Restore
from the trained checkpoint. For CT and MRI, prepare reference and restored volumes, then run
the listed segmentation tool before scoring. The scoring step writes the table and
`task_status.json` to the run folder. The `--identity` option on `restore` checks the
pipeline with degraded inputs in place of restored images.

## Additional dependencies

| Environment | Used for | Main packages |
|---|---|---|
| `env-prep` | preparation and property scripts | NumPy, pandas, pyarrow, Pillow, h5py, pydicom |
| `env-lodopab` | `prepare_lodopab_external.py` | the first study's pins: ODL 0.8.1, ASTRA 2.5.0, NumPy 1.26.4 |
| `env-task` | feasibility of the CT measure, loading checks | PyTorch (CPU), TotalSegmentator, nibabel |
| `env-synthseg` | feasibility of the MRI measure | Python 3.8, TensorFlow 2.2, Keras 2.3.1 (as the SynthSeg repository asks) |
