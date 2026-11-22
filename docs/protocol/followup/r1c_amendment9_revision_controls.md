# R1-C Amendment 9: revision controls (higher curvature, an affine-normalized Euclidean generator, extra factorial seeds)

Fixed 2026-11-17 18:41 CET, before any run below existed. Readings are fixed here; only the "Pre-launch checks" and
"Scheduling" sections are completed after the CPU checks and before the first run starts.

**Why it was added.** Blind mock reviews of the TNNLS draft (17 November, rounds 2 and 3 and the final scientific
review of v7.4) repeatedly asked for:
1. curvature beyond R = 1 (the study stops at R = 1, where features stay within ball radius 0.762);
2. a standard Euclidean generator, because E/E mirrors the non-affine normalization of the hyperbolic generator and its
   clean PSNR on JSRT is only 0.29 dB above the identity map;
3. more seeds in the factorial cells that carry the post hoc collapse rule (A12 and A23 have two valid seeds each).
The owner decided not to add these to the current submission and to run them now, so that the results are ready if a
revision asks for them. They are not part of the submitted manuscript.

**Results seen when this was fixed.** Everything up to Amendment 7 and Deviations 4-5, and the post hoc round-2
analyses (r2_round2): JSRT C0/C1 with eight seeds; LoDoPaB-CT C0 - C1 (-1.88 dB AUC); the R = 0.5 points on both tasks
(LoDoPaB-CT mean AUC C0 8.82, R = 0.5 6.83, C1 6.94; JSRT C0 5.52, R = 0.5 4.84, C1 7.05); the L1-only arms; the one-
property arms (A12 0 of 2 valid seeds collapsed, A13 0 of 3, A23 2 of 2); the factorial reading "collapse iff neither
the feature down-scaling nor the calibrated initialization" (21 of 21 valid seeds).

**Status.** Post hoc and exploratory, like the whole follow-up. Every earlier reading is unchanged. The blocks are
independent. New results are reported whatever they show.

## Common to all blocks

- Same data, update budget (100,000 generator updates; 5,000 reconstruction warm-up and 95,000 adversarial updates),
  optimizer, EMA, evaluator (followup_evaluate_a2.py, locked test sets, all corruption families) and hardware as the
  existing follow-up runs, unless stated.
- Validity (section 5.1) per run: clean PSNR must exceed the identity map; an invalid run is reported as a run that did
  not train and is excluded, with no replacement.
- Collapse: below-identity rate > 0.5 at sigma = 75. Counts as k of n with exact (Clopper-Pearson) 95% bounds.
- Intervals: the crossed bootstrap (10,000 replicates; paired where seeds are shared, unpaired otherwise, as in
  Deviation 4) and the crossed random-effects interval. A conclusion is stated without qualification only where both
  intervals agree.
- Absolute measures (mean PSNR over sigma > 0, PSNR at sigma = 75) are reported next to the AUC, as in r2_round2.

## Code trees

The trees that produced earlier results stay unchanged; new trees carry only the minimal changes below.
- `code_a2b` = `code_a2` (the LoDoPaB-CT tree) with the radial_scale_R upper bound raised from 1 to 2 in
  `phase1_config.py` and `models/reduced_form.py` (train and eval). The radial-scale family is unchanged:
  c = c1 R^2, m = m1 R; the layer-norm cap depends only on m/sqrt(c) and is unchanged.
- `code_a4` = `code_a3` (the JSRT tree) with the same R bound change, plus an optional affine layer normalization
  for the Euclidean generator: config key `layer_norm_affine` (default false and omitted from serialization, so
  every existing config resolves unchanged) and `models/euclidean_affine.py`. With it, every layer normalization of
  HyperJAX's Euclidean U-Net is followed by a learnable per-channel scale and shift (gamma = 1, beta = 0 at
  initialization); every other operation is HyperJAX's own E/E code path. HyperJAX itself is unchanged (source hash
  332c5f48...).
- 9d uses `code_a3`, the tree of A12/A23 seeds 1001-1003; only config files were added.

## Runs and readings (queue order, longest first)

### 9a. LoDoPaB-CT, R = 2

- **Runs.** Reduced-form trainer, R = 2 (c = 0.1 R^2 = 0.4, m = 2), seeds 1001-1003, `code_a2b`, CT environment and
  trainer. Configs are the Deviation 5 R = 0.5 configs of the same seed with only the run id and radial_scale_R changed.
- **Reading (descriptive).** AUC and collapse over R in {0, 0.5, 1, 2} (C0 seeds 1001-1005, the R = 0.5 arm, C1 valid
  seeds 1004 and 1006-1009, R = 2). R = 2 vs C1 (unpaired crossed) and vs C0 (paired over shared seeds 1001-1003).
  "More robust than R = 1" only if the bootstrap interval of R = 2 vs C1 excludes 0 in its favour and the random-effects
  interval agrees; "less robust than R = 1" symmetrically; otherwise "no difference shown".

### 9b. JSRT, R = 2

- **Runs.** Seeds 1001-1003, `code_a4`, the same design. Configs are the Amendment 7 (7f) JSRT R = 0.5 configs of the
  same seed with only the run id and radial_scale_R changed.
- **Reading.** As 9a, against JSRT C0 (eight seeds) and C1 (seven valid seeds), paired over shared seeds.

### 9c. JSRT, Euclidean generator with affine layer normalization

- **Runs.** The original E/E configuration (post_m4_generator_confirmatory) with protocol.mode posthoc, a new run id
  and `layer_norm_affine: true`; seeds 1001-1003; `code_a4`.
- **Reading.**
  - collapse in at least 2 of 3 valid seeds: "the Euclidean collapse does not depend on the non-affine normalization";
  - 0 of 3: "the Euclidean collapse depends on the non-affine normalization";
  - otherwise "inconclusive".
  - Also reported: AUC and absolute measures vs E/E and vs C0 (paired over seeds 1001-1003), and clean PSNR against
    the identity map.
- A pix2pix-style (batch- or instance-normalized) generator is not run: none exists in the code base, and no new
  architecture code is written for this amendment.

### 9d. JSRT, extra seeds in the key factorial cells

- **Runs.** A12 (calibrated initialization only) and A23 (bias tie only), seeds 1004, 1005 and 1006 each, `code_a3`;
  configs are the seed-1001 configs with only the run id and seed changed.
- **Reading.** The post hoc rule "collapse iff neither the feature down-scaling nor the calibrated initialization" is
  re-counted with the new seeds: consistent and inconsistent valid seeds, and the two-sided Fisher exact test of collapse
  against "neither property present" over all valid factorial seeds. The rule is reported as supported only if no new
  seed contradicts it.

## Pre-launch checks

Completed 2026-11-17 18:47 CET, before the first run; CPU only (`checks/a9/validate_a9.py`, outputs
`checks/a9/validation_code_a2b.json`, `validation_code_a4.json`, `validation_code_a3.json`; all_ok true for all three).
- **Configs.** Every new config loads with `load_phase1_config` and has the intended id and fields. Each differs from its
  template only in the allowed lines: run id and radial_scale_R (9a, 9b); protocol mode, run id and
  `layer_norm_affine: true` (9c); run id and seed (9d).
- **R = 2 stability (9a, 9b).** For every seed, the generator at initialization (before the R = 1 calibration the trainer
  performs) gives outputs in (0, 1) and finite gradients; the maximum normalized feature radius is 0.94-0.96 and the
  mean 0.81-0.89. As a stress test, the end-of-warm-up R = 1 parameters (update 5,000 of the C1 run of the same JSRT
  seed; of LoDoPaB-CT C1 seed 1004 for the CT seeds, which have no C1 run of their own) evaluated at R = 2 also give
  outputs in (0, 1) and finite gradients, with maximum normalized radius 0.95-0.96. The runs are numerically stable to
  start.
- **Affine layer normalization (9c).** For every seed, the affine generator's original parameters are identical to the
  E/E parameters of the same seed, and its output at initialization equals the non-affine E/E output exactly (maximum
  absolute difference 0.0). The scales and shifts receive finite, non-zero gradients, and the parameter tree survives a
  checkpoint save/load round trip. Parameters: 4,901,313 against 4,896,449 for E/E (4,864 scales and shifts).
- **A12/A23 seeds (9d).** Each new generator builds and gives outputs in (0, 1).

## Scheduling

Pool 7 (`pool7_worker.sh`, `claims7`, `pool7.log`), derived from pool 6: one process per GPU on GPU1 of each server under
the weekday rule, temporary workers on fully free GPUs in the weekend window only (local watcher
`pool7_watcher.sh`). Queue order: 9a (three LoDoPaB-CT runs, about 10.6 h each), 9b (three JSRT runs, about 5.9 h),
9c (three, about 3.3 h), 9d (six, about 3.3 h); 15 runs, about 95 GPU-hours. A run already started is never interrupted.

**First launch aborted, restart (2026-11-17 19:34 CET).** The first launch (18:47 CET) failed before any training step on
LoDoPaB-CT: the CT training entry point accepts only an overlay environment audited for its own source tree, and the
audited environment belonged to `code_a2`. The two JSRT R = 2 runs that had started (seeds 1001 and 1002) were stopped
after about three minutes, before any checkpoint or evaluation, so the restart starts all runs from scratch. Their
claims, run folders and the first pool7.log were set aside with the suffix `_aborted_20261117T183341Z`. A new
overlay environment for `code_a2b` was built and audited with the project's own script
(`scripts/cuda/create_a6000_ct_env.sh`, status PASSED on both servers, environment
`a6000-cuda12-ct-py311-r1c-a9`), the CT environment check was run successfully on both servers, and pool 7 was
restarted with the same queue, runs, readings and code trees. No result of any Amendment 9 run had been produced.
