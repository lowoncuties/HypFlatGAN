# R1-C Amendment 10: Euclidean baselines (more E/E seeds, a standard residual U-Net, E/E plus the hyperbolic properties)

Fixed 2026-11-19 13:50 CET, before any run below existed. Readings are fixed here. Only the "Pre-launch checks" and
"Scheduling" sections are completed after the CPU checks and before the first run starts.

**Why it was added.** An internal pre-submission review of the TNNLS draft (version 2, 19 November) asked for:
- (P1-R1) more seeds for the cheap Euclidean arms that carry the main contrast (E/E and E/E+aug, 3 seeds each), with
  a pooled two-task collapse test;
- (P2-R4) a standard Euclidean baseline, meaning affine normalization, a residual output and a short learning-rate
  tuning;
- (P2-R4) direct tests of the paper's practical recommendation: E/E plus the feature down-scaling, and E/E plus the
  calibrated initialization.

The owner asked for this work "at the parallel branch". The runs do not change the submitted manuscript until the
owner decides to add them.

**Results seen when this was fixed.** Everything up to Amendment 9 and Deviations 1-5, including:
- E/E with affine layer normalization collapsed in 3 of 3 seeds (Amendment 9, 9c);
- curvature R = 2 matched R = 1 on LoDoPaB-CT;
- the post hoc factorial rule now has 23 consistent and 2 inconsistent valid seeds (A23 seeds 1004 and 1006 did not
  collapse). Collapse never occurred with the down-scaling or the calibration present (0 of 18).

**Status.** Post hoc and exploratory, like the whole follow-up. Every earlier reading is unchanged. The blocks are
independent. New results are reported whatever they show.

## Common to all blocks

- Same data, update budget (100,000 generator updates: 5,000 reconstruction warm-up, 95,000 adversarial), optimizer
  (Adam, beta1 0.5, beta2 0.999), EMA, loss, batch, evaluator (`followup_evaluate_a2.py`: locked test sets, paper
  corruption profile, 5 replicates, tiles 256/128) and hardware as the existing follow-up runs, unless stated.
- **Validity (section 5.1) applies to every run of this amendment.** A run is valid only if its clean test PSNR exceeds
  the identity map. An invalid run is reported as a run that did not train and is excluded, with no replacement.
- **The original comparison.** The rule was introduced for the follow-up and was not applied to the 28-model
  comparison. There, E/E seed 1001 has clean JSRT PSNR 32.25 dB, below the identity map (32.58 dB). Every observation
  statistic in this amendment is therefore reported both with and without that seed.
- **Collapse:** below-identity rate > 0.5 at sigma = 75. Counts are k of n with exact (Clopper-Pearson) 95% bounds.
- **Intervals:** the crossed bootstrap (10,000 replicates; paired where seeds are shared, unpaired otherwise, as in
  Deviation 4) and the crossed random-effects interval. A conclusion is stated without qualification only where both
  intervals agree. The absolute measures (mean PSNR over sigma > 0; PSNR at sigma = 75) are reported next to the AUC.
- **Margin:** delta = 1.9 dB (JSRT) and delta_L = 2.0 dB (LoDoPaB-CT), as fixed in the protocol.

## Code trees

The trees that produced earlier results stay unchanged.
- **Blocks 10a and 10d** use the existing trees with configuration changes only:
  - JSRT: `code_a3`, whose resolution of the original E/E configurations was checked identical in Amendment 6;
  - LoDoPaB-CT: `code_a2` with its audited CT environment (`a6000-cuda12-ct-py311-r1c-flat-v1`).
- **Blocks 10b and 10c** use `code_a5` = `code_a4` plus three post hoc Euclidean-generator keys, each off by default
  and omitted from serialization, so every existing configuration resolves unchanged:
  - `residual_output` (10b): the generator returns clip(input + head, 0, 1) instead of sigmoid(head), with the 1x1
    head kernel and bias initialized to zero, so the generator is the identity map at initialization.
  - `feature_down_scaling` (10c): the input is multiplied by `input_tangent_scale` (0.1) and every layer
    normalization output by min(1, m / (sqrt(c) sqrt(C))) with c = `curvature` (0.1), m = `max_radial_argument` (1)
    and C the channel count. These are the constants by which the flat network C0 scales its input and its
    normalized features (Proposition 3; HyperJAX `poincare_tangent_layer_norm_coordinates`); the A2 ablation removes
    exactly these two.
  - `euclidean_calibration` (10c): the Euclidean counterpart of the calibration of the hyperbolic generator (paper
    Equation 9: the mean squared distance of a layer's outputs from the origin equals that of its inputs). Each
    Euclidean convolution kernel and the head kernel is multiplied by the scale s that makes the mean squared
    per-pixel norm of the layer output equal to that of its input, on the same real calibration batch as H/E (8
    training crops, the same calibration seed), with the layer inputs captured once from the uncalibrated network.
    With zero biases a Euclidean convolution is linear in s, so s has the closed form sqrt(mean |x|^2 / mean |Wx|^2).
- `code_a5/eval` carries the identical model and configuration files, so the evaluator builds each generator from its
  run's configuration.

## Runs and readings (queue order)

### 10b. A standard Euclidean U-Net generator on JSRT

**Model.** The original E/E configuration (post_m4_generator_confirmatory) with protocol.mode posthoc, a new run id,
`layer_norm_affine: true` (Amendment 9) and `residual_output: true`. Everything else is as E/E: Kaiming
initialization, zero biases, ReLU, average pooling, bilinear upsampling, skip concatenation, the same discriminator,
losses and schedule.

**Learning-rate tuning, on training data only.**
- **Split:** `manifests/jsrt_bone/a10_lr_tuning_fold0_v1.parquet`, made by `checks/a10/make_tuning_manifest.py` from the
  fold-0 training manifest.
  - Within each stratum, rows are sorted by sample_id, shuffled with numpy PCG64(20261119), and the first round(0.2 n)
    become "validation".
  - Result: 38 validation and 153 training radiographs; manifest sha256 93cf350a…; ID list
    `checks/a10/lr_tuning_validation_ids.csv`, sha256 614f9516….
  - The locked test set is not used for tuning.
- **Candidates:** learning rates x0.3, x1 and x3 of the E/E rate (generator and discriminator together: 6e-5, 2e-4,
  6e-4). One seed (1001) each, trained on the 153 training radiographs for the standard schedule.
- **Validation evaluation:** the development evaluator (`hypergan_exp.evaluation.phase1`, validation split only) on
  the 38 validation radiographs, clean input, tiles 256/128.
- **Selection rule, fixed:**
  - the candidate with the highest mean validation clean PSNR;
  - a candidate whose validation clean PSNR does not exceed the identity map on the validation radiographs is excluded;
  - differences below 0.05 dB are ties, broken in favour of x1, then the smaller rate;
  - if every candidate is excluded, x1 is used.
  - The selection is written once to `checks/a10/lr_selection.json` before any main run starts.

**Main runs.** Seeds 1001-1005 at the selected rate, trained on the full fold-0 training set (191 radiographs) and
evaluated on the locked test set.

**Reading.**
- collapse in at least 2 of 5 valid seeds: "a standard residual, affine-normalized, tuned Euclidean U-Net also
  collapses";
- 0 of 5: "it does not collapse";
- otherwise "inconclusive".
- Also reported: AUC and absolute measures vs E/E (paired over the shared seeds; unpaired over all valid E/E seeds
  after 10a) and vs C0 (paired over seeds 1001-1005); clean PSNR against the identity map.

### 10c. E/E plus one hyperbolic property, JSRT

**Runs.** Seeds 1001-1005 each, in `code_a5`, with the original E/E trainer step and configuration (protocol.mode
posthoc, new run id). Only the stated key changes:
- `ee_downscale`: `feature_down_scaling: true`;
- `ee_calib`: `euclidean_calibration: true` with `calibration_batch_size: 8` (as H/E). `calibration_max_steps` stays 0;
  the closed form needs no Newton steps.

**Reading, per arm.**
- 0 of 5 valid seeds collapse AND the bootstrap interval of (arm vs E/E) lies above +delta (the arm keeps at least
  half of the hyperbolic advantage over E/E): "the property gives the Euclidean generator the robustness";
- at least 2 of 5 collapse: "it does not";
- otherwise "inconclusive".
- Stated without qualification only if the random-effects interval agrees.
- Also reported: arm vs C0 (paired over seeds 1001-1005) and the absolute measures.

### 10a. More seeds for E/E and E/E+aug, JSRT

**Runs.** E/E seeds 1004-1008 (the original configuration with protocol.mode posthoc and a new run id). E/E+aug seeds
1004-1008 (the R1-A noise-augmentation configuration, i.e. the original E/E configuration with
gaussian_sigma_max_8bit 25 and posthoc mode). Seed and run id are the only further changes. `code_a3`; 10 runs.

**Evaluator check.** Before 10a is analysed, the original E/E seed-1001 checkpoint and the E/E+aug seed-1001
checkpoint are re-evaluated with this amendment's evaluator (`followup_evaluate_a2.py`, `code_a3/eval`). Their
per-image metrics must reproduce the stored originals (confirmatory and R1-A evaluations) to 1e-4 dB. Only then are
new and original seeds pooled. If they do not, the new seeds are analysed separately, and the discrepancy is
reported.

**Reading.**
- Collapse counts of E/E and E/E+aug over 8 seeds, with exact bounds.
- The observation contrast C0 vs E/E over the shared seeds 1001-1008 (paired) on AUC and the absolute measures.
- E/E+aug vs C1+aug over the shared seeds 1001-1003.
- The pooled two-task Fisher exact test of collapse, E/E vs H/E. It is reported with the original counts (E/E 5 of 6,
  H/E 0 of 6; two-sided p = 0.015) and with all valid E/E seeds after 10a (and 10d if it runs).
- Every observation statistic with and without E/E seed 1001.

### 10d. Optional: more E/E seeds on LoDoPaB-CT

**Runs.** E/E seeds 1004-1008 in the original LoDoPaB-CT configuration (posthoc mode, new run id), `code_a2`, CT
environment and trainer. It is queued last and runs only if the GPUs reach it.

**Reading.** As 10a, on LoDoPaB-CT: collapse counts over 8 seeds, C0 vs E/E over the shared seeds 1001-1005, and the
pooled Fisher test.

## Pre-launch checks

Completed 2026-11-19, before the first run (pool 8 started 14:02 CET). CPU only: `checks/a10/validate_a10.py`, outputs
`checks/a10/validation_code_a{2,3,4,5}.json`, all_ok true for all four.

- **code_a5.** Made as a copy of `code_a4`, then patched by `checks/a10/patch_a10.py`. The full diff is
  `code_a5_vs_code_a4.diff`: the new `models/euclidean_controls.py`, three keys in `phase1_config.py`, the Euclidean
  branch and output of `models/phase1.py`, and the calibration branch of `training/phase1.py`. The train and eval
  copies of the model and config files are identical.
- **Configs.** Every new config loads, and differs from its template only in the allowed lines:
  - 10b: protocol mode, run id, seed, `layer_norm_affine`, `residual_output`, the two learning rates, and the manifest
    for the tuning runs;
  - 10c: protocol mode, run id, seed, and `feature_down_scaling` or `euclidean_calibration` with
    calibration_batch_size;
  - 10a: protocol mode, run id, seed, and gaussian_sigma_max_8bit for E/E+aug;
  - 10d: protocol mode, run id, seed.
  The R1-A E/E+aug seed-1001 config was copied unchanged into `code_a3` for the evaluator check (sha256 13e0ef0d…).
- **Unchanged original E/E.** The original JSRT E/E seed-1001 config resolves to the same YAML in `code_a3`,
  `code_a4` and `code_a5`. Config hash 020b22d9…; the resolved YAML's sha256 is 310ce2ff…, equal to the
  `resolved_config.yaml` recorded by the original confirmatory run. Its generator output on a fixed probe batch is
  identical across the three trees (maximum absolute difference 0.0).
- **Control forward.** With every option off, `apply_control_with_intermediates` equals HyperJAX's E/E forward exactly
  (0.0).
- **Feature down-scaling.** For C = 32, 64, 128, 256 and 512, the Euclidean layer normalization times
  min(1, m / (sqrt(c) sqrt(C))) equals HyperJAX's tangent layer normalization with the radial cap (c = 0.1, m = 1)
  exactly (0.0). The factors are 0.559, 0.395, 0.280, 0.198 and 0.140. The input scale (0.1) equals C0's configured
  input scale. The E/E+down-scaling generator starts from the same parameters as E/E and gives outputs in (0.22, 0.66).
- **Standard U-Net (10b).** The residual, affine-normalized generator equals the identity map at initialization
  (maximum absolute difference 0.0) for all three learning rates. Its gradients are finite, and the head kernel
  receives a non-zero gradient (norm 3.55).
- **Euclidean calibration (10c).** On the real calibration batch of seed 1001 (8 training crops, the H/E calibration
  seed), all 19 kernels get finite scales (encoder.0.first 0.114 … output head), with relative residuals at most
  8.5e-7. A bisection on the same residual, a second independent solution, agrees with the closed form to 4.3e-7.
  The calibration changes the initial output by at most 0.34, through the head, as expected under the non-affine
  normalization.
- **Tuning split.** 153 training and 38 validation radiographs load from the tuning manifest (sha256 93cf350a…).
- **Learning-rate selection (`checks/a10/select_lr.py`).** The identity map on the 38 validation radiographs is
  32.460 dB, computed with the evaluator's checksum-verified loader. A self-test on synthetic tuning results gives the
  rule's choice in four cases (a tie with one failed run → x1; a clear best → x3; a tie among the eligible → x0.3;
  every candidate excluded → x1), marks the other ten main runs not selected, and refuses a second selection.

## Scheduling

Pool 8 (`pool8_worker.sh`, `claims8`, `pool8.log`), derived from pool 7.
- **GPUs.** One process per GPU on GPU1 of each server under the weekday rule; temporary workers on fully free GPUs in
  the weekend window only, through the local watcher `pool8_watcher.sh`.
- **Queue order:**
  1. 10b tuning (3);
  2. 10b main runs (5 of the 15 configs; they wait for `lr_selection.json`, and `select_lr.py` marks the other ten
     not selected);
  3. 10c (10);
  4. the evaluator check (2 evaluations);
  5. 10a (10);
  6. 10d (5).
  While the selection is pending, workers take 10c. A run already started is never interrupted.
- **A failed tuning run** (a FAILED marker and no validation metrics, e.g. a non-finite loss) has no score and is
  excluded like a candidate at or below the identity map. Fixed before launch so that the selection cannot stall.
